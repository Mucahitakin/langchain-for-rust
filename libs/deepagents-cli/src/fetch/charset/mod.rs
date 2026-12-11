//! A port of `charset_normalizer` 3.5.2 (`from_bytes`, `best`, and the
//! legacy `detect` that requests' `Response.apparent_encoding` calls), with
//! Python's codecs, so that bodies without a declared charset decode as
//! requests decodes them.
//!
//! The tables in `tables/` are generated from Python 3.14 and
//! `charset_normalizer` 3.5.2: per code point `CharInfo` facts (Python's
//! `unicodedata`), the language frequencies and other constants, and
//! Python's codecs probed byte by byte.

mod cd;
mod codecs;
mod md;
mod pysort;
#[allow(clippy::unreadable_literal, clippy::too_many_lines)]
mod tables;

pub(crate) use codecs::{DecodeError, Errors, decode};
use tables::constants::{
    CHARDET_CORRESPONDENCE, ENCODING_LANGUAGES, ENCODING_MARKS, IANA_NAMES,
    IANA_SUPPORTED_MB_FIRST, MULTI_BYTE, MULTIBYTE_SEARCH_RADIUS, SIMILAR, TOO_BIG_SEQUENCE,
};

/// Python's `sum()` of floats (Neumaier compensation, CPython 3.12+).
pub(crate) fn py_sum(values: &[f64]) -> f64 {
    let mut result = 0.0_f64;
    let mut c = 0.0_f64;
    for &x in values {
        let t = result + x;
        if result.abs() >= x.abs() {
            c += (result - t) + x;
        } else {
            c += (x - t) + result;
        }
        result = t;
    }
    if c != 0.0 && c.is_finite() {
        result += c;
    }
    result
}

fn is_multi_byte(encoding: &str) -> bool {
    MULTI_BYTE.contains(&encoding)
}

fn encoding_languages(encoding: &str) -> &'static [&'static str] {
    ENCODING_LANGUAGES.iter().find(|(e, _)| *e == encoding).map_or(&[], |(_, l)| l)
}

/// `_IANA_NAMES.get(name)`.
fn iana_lookup(name: &str) -> Option<&'static str> {
    IANA_NAMES.binary_search_by(|(k, _)| (*k).cmp(name)).ok().map(|i| IANA_NAMES[i].1)
}

/// `any_specified_encoding`.
fn any_specified_encoding(sequence: &[u8]) -> Option<&'static str> {
    let zone = &sequence[..sequence.len().min(8192)];
    let lowered = zone.to_ascii_lowercase();
    let has = |needle: &[u8]| lowered.windows(needle.len()).any(|w| w == needle);
    if !has(b"coding") && !has(b"charset") {
        return None;
    }
    // `decode("ascii", errors="ignore")`, then the case-insensitive regex.
    let text: Vec<u8> = zone.iter().copied().filter(u8::is_ascii).collect();
    let lower = text.to_ascii_lowercase();
    let mut i = 0;
    while i < lower.len() {
        let keyword = [&b"encoding"[..], b"charset", b"coding"]
            .into_iter()
            .find(|k| lower[i..].starts_with(k));
        if let Some(keyword) = keyword {
            let mut j = i + keyword.len();
            let separators =
                lower[j..].iter().take(10).take_while(|b| matches!(b, b':' | b'=' | b' ')).count();
            if separators > 0 {
                j += separators;
                if matches!(lower.get(j), Some(b'"' | b'\'')) {
                    j += 1;
                }
                let name_len = lower[j..]
                    .iter()
                    .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
                    .count();
                if name_len > 0 {
                    let name = String::from_utf8_lossy(&lower[j..j + name_len]).replace('-', "_");
                    if let Some(encoding) = iana_lookup(&name) {
                        return Some(encoding);
                    }
                    i = j + name_len;
                    if matches!(lower.get(i), Some(b'"' | b'\'')) {
                        i += 1;
                    }
                    continue;
                }
            }
        }
        i += 1;
    }
    None
}

/// `identify_sig_or_bom`.
fn identify_sig_or_bom(sequence: &[u8]) -> (Option<&'static str>, &'static [u8]) {
    ENCODING_MARKS
        .iter()
        .find(|(_, mark)| sequence.starts_with(mark))
        .map_or((None, b""), |&(encoding, mark)| (Some(encoding), mark))
}

/// `CharsetMatch`.
struct CharsetMatch {
    encoding: &'static str,
    chaos: f64,
    has_sig_or_bom: bool,
    languages: cd::CoherenceMatches,
    /// `str(self)`, decoded on demand.
    string: Option<Vec<char>>,
    payload_len: usize,
    leaves: Vec<&'static str>,
}

impl CharsetMatch {
    fn new(
        encoding: &'static str,
        chaos: f64,
        has_sig_or_bom: bool,
        languages: cd::CoherenceMatches,
        string: Option<Vec<char>>,
        payload_len: usize,
    ) -> Self {
        Self { encoding, chaos, has_sig_or_bom, languages, string, payload_len, leaves: Vec::new() }
    }

    fn coherence(&self) -> f64 {
        self.languages.first().map_or(0.0, |&(_, r)| r)
    }

    /// `str(self)`.
    fn string(&mut self, payload: &[u8]) -> &[char] {
        if self.string.is_none() {
            let text = decode(self.encoding, payload, Errors::Strict).unwrap_or_default();
            let mut chars: Vec<char> = text.chars().collect();
            if self.has_sig_or_bom && self.encoding == "utf_7" && chars.first() == Some(&'\u{feff}')
            {
                chars.remove(0);
            }
            self.string = Some(chars);
        }
        self.string.as_deref().unwrap_or_default()
    }

    #[allow(clippy::cast_precision_loss)]
    fn multi_byte_usage(&mut self, payload: &[u8]) -> f64 {
        if self.payload_len == 0 {
            return 0.0;
        }
        1.0 - self.string(payload).len() as f64 / self.payload_len as f64
    }

    /// `self < other`.
    fn lt(&mut self, other: &mut Self, payload: &[u8]) -> bool {
        let chaos_difference = (self.chaos - other.chaos).abs();
        let coherence_difference = (self.coherence() - other.coherence()).abs();
        if chaos_difference < 0.005 && coherence_difference > 0.02 {
            return self.coherence() > other.coherence();
        }
        if chaos_difference < 0.005 {
            if self.payload_len >= TOO_BIG_SEQUENCE {
                return self.chaos < other.chaos;
            }
            return self.multi_byte_usage(payload) > other.multi_byte_usage(payload);
        }
        self.chaos < other.chaos
    }
}

/// `CharsetMatches`.
struct CharsetMatches {
    results: Vec<CharsetMatch>,
    sorted: bool,
}

impl CharsetMatches {
    fn new() -> Self {
        Self { results: Vec::new(), sorted: true }
    }

    /// `append`: a match decoding to the same text with the same chaos
    /// becomes a sub-match.
    fn append(&mut self, mut item: CharsetMatch, payload: &[u8]) {
        if item.payload_len < TOO_BIG_SEQUENCE {
            let text = item.string(payload).to_vec();
            for existing in &mut self.results {
                if existing.chaos == item.chaos && existing.string(payload) == text.as_slice() {
                    existing.leaves.push(item.encoding);
                    return;
                }
            }
        }
        self.results.push(item);
        self.sorted = false;
    }

    /// `best()`.
    fn best(mut self, payload: &[u8]) -> Option<CharsetMatch> {
        if !self.sorted {
            py_list_sort(&mut self.results, payload);
        }
        self.results.into_iter().next()
    }

    /// `self[encoding]`: the first match that could be from it.
    fn take(self, encoding: &str) -> Option<CharsetMatch> {
        self.results.into_iter().find(|m| m.encoding == encoding || m.leaves.contains(&encoding))
    }
}

/// `list.sort()` of the matches, with `CharsetMatch.__lt__` (which decodes
/// lazily, hence the index indirection).
fn py_list_sort(items: &mut Vec<CharsetMatch>, payload: &[u8]) {
    let mut order: Vec<usize> = (0..items.len()).collect();
    pysort::list_sort(&mut order, |a, b| {
        if a == b {
            return false;
        }
        let (x, y) = if a < b {
            let (left, right) = items.split_at_mut(b);
            (&mut left[a], &mut right[0])
        } else {
            let (left, right) = items.split_at_mut(a);
            (&mut right[0], &mut left[b])
        };
        x.lt(y, payload)
    });
    let mut slots: Vec<Option<CharsetMatch>> = items.drain(..).map(Some).collect();
    items.extend(order.into_iter().filter_map(|i| slots[i].take()));
}

/// `cut_sequence_chunks`: decoded chunks for the mess and coherence
/// probes, produced lazily as Python's generator produces them.
struct Chunks<'a> {
    sequences: &'a [u8],
    encoding: &'a str,
    offsets: &'a [usize],
    next: usize,
    chunk_size: usize,
    bom_or_sig_available: bool,
    strip_sig_or_bom: bool,
    sig_payload: &'a [u8],
    is_multi_byte_decoder: bool,
    /// The payload, when decoded and not empty.
    decoded: Option<&'a [char]>,
    deferred_decoding: bool,
}

impl Chunks<'_> {
    fn with_sig(&self, cut: &[u8]) -> Vec<u8> {
        if self.bom_or_sig_available && !self.strip_sig_or_bom {
            [self.sig_payload, cut].concat()
        } else {
            cut.to_vec()
        }
    }

    /// The next chunk; `None` once the generator is exhausted.
    fn next_chunk(&mut self) -> Option<Result<Vec<char>, DecodeError>> {
        loop {
            let &i = self.offsets.get(self.next)?;
            self.next += 1;
            let chunk_size = self.chunk_size;
            if let Some(decoded) = self.decoded.filter(|_| self.encoding.starts_with("iso2022_")) {
                let offset = i * decoded.len() / self.sequences.len();
                let chunk = py_slice(decoded, offset, offset + chunk_size);
                return (!chunk.is_empty()).then(|| Ok(chunk.to_vec()));
            }
            if let Some(decoded) = self.decoded.filter(|_| !self.is_multi_byte_decoder) {
                let chunk = py_slice(decoded, i, i + chunk_size);
                return (!chunk.is_empty()).then(|| Ok(chunk.to_vec()));
            }
            if self.deferred_decoding {
                let base = if self.strip_sig_or_bom {
                    &self.sequences[self.sig_payload.len()..]
                } else {
                    self.sequences
                };
                let cut = py_slice(base, i, i + chunk_size);
                if cut.is_empty() {
                    return None;
                }
                return Some(
                    decode(self.encoding, cut, Errors::Strict).map(|t| t.chars().collect()),
                );
            }
            let chunk_end = i + chunk_size;
            if chunk_end > self.sequences.len() + 8 {
                continue;
            }
            return Some(self.multi_byte_chunk(i, chunk_end));
        }
    }

    fn multi_byte_chunk(&self, i: usize, chunk_end: usize) -> Result<Vec<char>, DecodeError> {
        let errors = if self.is_multi_byte_decoder { Errors::Ignore } else { Errors::Strict };
        let cut = self.with_sig(py_slice(self.sequences, i, chunk_end));
        let mut chunk: Vec<char> = decode(self.encoding, &cut, errors)?.chars().collect();
        if !self.is_multi_byte_decoder || i == 0 {
            return Ok(chunk);
        }
        let Some(decoded) = self.decoded else { return Ok(chunk) };
        let check = self.chunk_size.min(16);
        let prefix: Vec<char> = py_slice(&chunk, 0, check).to_vec();
        let expected = i * decoded.len() / self.sequences.len();
        let start = expected.saturating_sub(MULTIBYTE_SEARCH_RADIUS);
        let end = decoded.len().min(expected + MULTIBYTE_SEARCH_RADIUS);
        let found_nearby = start <= end && find(&decoded[..end], &prefix, start);
        if found_nearby || find(decoded, &prefix, 0) {
            return Ok(chunk);
        }
        #[allow(clippy::cast_possible_wrap)]
        for j in ((i as isize - 3)..=(i as isize)).rev() {
            let from = if j < 0 {
                self.sequences.len().saturating_sub(j.unsigned_abs())
            } else {
                j.unsigned_abs()
            };
            let cut = self.with_sig(py_slice(self.sequences, from, chunk_end));
            chunk = decode(self.encoding, &cut, Errors::Ignore)?.chars().collect();
            if find(decoded, py_slice(&chunk, 0, check), 0) {
                break;
            }
        }
        Ok(chunk)
    }
}

/// `seq[start:end]` for non-negative bounds.
fn py_slice<T>(seq: &[T], start: usize, end: usize) -> &[T] {
    let end = end.min(seq.len());
    if start >= end { &[] } else { &seq[start..end] }
}

/// `needle in haystack[start:]` (an empty needle is always found).
fn find(haystack: &[char], needle: &[char], start: usize) -> bool {
    if needle.is_empty() {
        return start <= haystack.len();
    }
    haystack.get(start..).is_some_and(|h| h.windows(needle.len()).any(|w| w == needle))
}

/// `charset_normalizer.from_bytes(sequences).best()`.
#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
fn from_bytes_best(sequences: &[u8]) -> Option<CharsetMatch> {
    const THRESHOLD: f64 = 0.2;
    const LANGUAGE_THRESHOLD: f64 = 0.1;
    let length = sequences.len();
    if length == 0 {
        return Some(CharsetMatch::new("utf_8", 0.0, false, Vec::new(), Some(Vec::new()), 0));
    }
    let (mut steps, mut chunk_size) = (5usize, 512usize);
    if length <= chunk_size * steps {
        steps = 1;
        chunk_size = length;
    }
    if steps > 1 && length / steps < chunk_size {
        chunk_size = length / steps;
    }
    let is_too_large_sequence = length >= TOO_BIG_SEQUENCE;

    let mut prioritized: Vec<&'static str> = Vec::new();
    let specified_encoding = any_specified_encoding(sequences);
    if let Some(specified) = specified_encoding {
        prioritized.push(specified);
    }
    let mut tested: Vec<&'static str> = Vec::new();
    let mut soft_failure_skip: Vec<&'static str> = Vec::new();
    let mut definitive_match_found = false;
    let mut definitive_target_languages: Vec<&'static str> = Vec::new();
    let mut post_definitive_sb_success_count = 0;
    const POST_DEFINITIVE_SB_CAP: usize = 7;
    let mut mb_definitive_match_found = false;
    let mut fallback_ascii: Option<CharsetMatch> = None;
    let mut fallback_u8: Option<CharsetMatch> = None;
    let mut fallback_specified: Option<CharsetMatch> = None;
    let mut results = CharsetMatches::new();
    let mut early_stop_results = CharsetMatches::new();

    let (sig_encoding, sig_payload) = identify_sig_or_bom(sequences);
    if let Some(sig) = sig_encoding {
        prioritized.insert(0, sig);
    }
    prioritized.push("ascii");
    if !prioritized.contains(&"utf_8") {
        prioritized.push("utf_8");
    }

    for &encoding in prioritized.iter().chain(IANA_SUPPORTED_MB_FIRST.iter()) {
        if tested.contains(&encoding) {
            continue;
        }
        tested.push(encoding);
        let bom_or_sig_available = sig_encoding == Some(encoding);
        let strip_sig_or_bom = bom_or_sig_available && !matches!(encoding, "utf_16" | "utf_32");
        if matches!(encoding, "utf_16" | "utf_32" | "utf_7") && !bom_or_sig_available {
            continue;
        }
        if soft_failure_skip.contains(&encoding) {
            continue;
        }
        if !codecs::known(encoding) {
            continue;
        }
        let is_multi_byte_decoder = is_multi_byte(encoding);
        if definitive_match_found {
            let languages = encoding_languages(encoding);
            if !languages.iter().any(|l| definitive_target_languages.contains(l)) {
                continue;
            }
        }
        if definitive_match_found
            && !is_multi_byte_decoder
            && post_definitive_sb_success_count >= POST_DEFINITIVE_SB_CAP
        {
            continue;
        }
        if mb_definitive_match_found && !is_multi_byte_decoder {
            continue;
        }
        let deferred_decoding = !is_multi_byte_decoder && !is_too_large_sequence;
        let stripped = if strip_sig_or_bom { &sequences[sig_payload.len()..] } else { sequences };
        let mut decoded_payload: Option<Vec<char>> = None;
        if is_too_large_sequence && !is_multi_byte_decoder {
            let probe = if strip_sig_or_bom {
                py_slice(sequences, sig_payload.len(), 500_000)
            } else {
                py_slice(sequences, 0, 500_000)
            };
            if decode(encoding, probe, Errors::Strict).is_err() {
                continue;
            }
        } else if !deferred_decoding {
            let decoded = if encoding == "utf_7" && bom_or_sig_available {
                decode(encoding, sequences, Errors::Strict).map(|text| {
                    let mut chars: Vec<char> = text.chars().collect();
                    if chars.first() == Some(&'\u{feff}') {
                        chars.remove(0);
                    }
                    chars
                })
            } else {
                decode(encoding, stripped, Errors::Strict).map(|text| text.chars().collect())
            };
            match decoded {
                Ok(chars) => decoded_payload = Some(chars),
                Err(_) => continue,
            }
        }

        let start = if bom_or_sig_available { sig_payload.len() } else { 0 };
        let step = (length / steps).max(1);
        let offsets: Vec<usize> = (start..length).step_by(step).collect();
        let multi_byte_bonus =
            is_multi_byte_decoder && decoded_payload.as_ref().is_some_and(|d| d.len() < length);
        let max_chunk_gave_up = (offsets.len() / 4).max(2);
        let mut early_stop_count = 0;
        let mut lazy_str_hard_failure = false;
        let mut md_chunks: Vec<Vec<char>> = Vec::new();
        let mut md_ratios: Vec<f64> = Vec::new();
        let mut chunks = Chunks {
            sequences,
            encoding,
            offsets: &offsets,
            next: 0,
            chunk_size,
            bom_or_sig_available,
            strip_sig_or_bom,
            sig_payload,
            is_multi_byte_decoder,
            decoded: decoded_payload.as_deref().filter(|d| !d.is_empty()),
            deferred_decoding,
        };
        let mut hard_failure = false;
        while let Some(chunk) = chunks.next_chunk() {
            let Ok(chunk) = chunk else {
                if deferred_decoding {
                    hard_failure = true;
                } else {
                    early_stop_count = max_chunk_gave_up;
                    lazy_str_hard_failure = true;
                }
                break;
            };
            let ratio = md::mess_ratio(&chunk, THRESHOLD);
            md_chunks.push(chunk);
            md_ratios.push(ratio);
            if ratio >= THRESHOLD {
                early_stop_count += 1;
            }
            if early_stop_count >= max_chunk_gave_up || (bom_or_sig_available && !strip_sig_or_bom)
            {
                break;
            }
        }
        if hard_failure {
            continue;
        }
        #[allow(clippy::cast_precision_loss)]
        let mean_mess_ratio =
            if md_ratios.is_empty() { 0.0 } else { py_sum(&md_ratios) / md_ratios.len() as f64 };
        if !lazy_str_hard_failure
            && is_too_large_sequence
            && !is_multi_byte_decoder
            && mean_mess_ratio < THRESHOLD
            && early_stop_count < max_chunk_gave_up
            && decode(encoding, &sequences[50_000.min(length)..], Errors::Strict).is_err()
        {
            continue;
        }
        if mean_mess_ratio >= THRESHOLD || early_stop_count >= max_chunk_gave_up {
            if let Some((_, similar)) = SIMILAR.iter().find(|(e, _)| *e == encoding) {
                soft_failure_skip.extend_from_slice(similar);
            }
            let fallback_candidate = matches!(encoding, "ascii" | "utf_8" | "utf_16" | "utf_32")
                || Some(encoding) == specified_encoding;
            if fallback_candidate && !lazy_str_hard_failure {
                if decoded_payload.is_none() {
                    match decode(encoding, stripped, Errors::Strict) {
                        Ok(text) => {
                            if !is_too_large_sequence {
                                decoded_payload = Some(text.chars().collect());
                            }
                        }
                        Err(_) => continue,
                    }
                }
                let entry = CharsetMatch::new(
                    encoding,
                    THRESHOLD,
                    bom_or_sig_available,
                    Vec::new(),
                    decoded_payload,
                    length,
                );
                if Some(encoding) == specified_encoding {
                    fallback_specified = Some(entry);
                } else if encoding == "ascii" {
                    fallback_ascii = Some(entry);
                } else {
                    fallback_u8 = Some(entry);
                }
            }
            continue;
        }
        if deferred_decoding {
            match decode(encoding, stripped, Errors::Strict) {
                Ok(text) => decoded_payload = Some(text.chars().collect()),
                Err(_) => continue,
            }
        }
        let target_languages = encoding_languages(encoding);
        let mut cd_ratios = Vec::new();
        if encoding != "ascii" {
            for chunk in &md_chunks {
                cd_ratios.push(cd::coherence_ratio(chunk, LANGUAGE_THRESHOLD, target_languages));
            }
        }
        let cd_ratios_merged = cd::merge_coherence_ratios(&cd_ratios);
        let keep_payload = !is_too_large_sequence
            || matches!(encoding, "ascii" | "utf_8")
            || Some(encoding) == specified_encoding;
        let decoded_len = decoded_payload.as_ref().map(Vec::len);
        let current_match = CharsetMatch::new(
            encoding,
            mean_mess_ratio,
            bom_or_sig_available,
            cd_ratios_merged.clone(),
            if keep_payload { decoded_payload } else { None },
            length,
        );
        let early_candidate =
            matches!(encoding, "ascii" | "utf_8") || Some(encoding) == specified_encoding;
        if early_candidate && mean_mess_ratio < 0.1 && mean_mess_ratio == 0.0 {
            return Some(current_match);
        }
        // `results.append(current_match)`; an early-stop candidate is the
        // same object in both lists.
        let early = early_candidate && mean_mess_ratio < 0.1;
        if early {
            let copy = CharsetMatch::new(
                encoding,
                mean_mess_ratio,
                bom_or_sig_available,
                cd_ratios_merged.clone(),
                current_match.string.clone(),
                length,
            );
            early_stop_results.append(copy, sequences);
        }
        results.append(current_match, sequences);

        if definitive_match_found && !is_multi_byte_decoder && mean_mess_ratio < 0.02 {
            post_definitive_sb_success_count += 1;
        }
        let specified_tested = specified_encoding.is_none_or(|s| tested.contains(&s));
        if !early_stop_results.results.is_empty()
            && specified_tested
            && tested.contains(&"ascii")
            && tested.contains(&"utf_8")
        {
            return early_stop_results.best(sequences);
        }
        if !definitive_match_found && !is_multi_byte_decoder {
            let best_coherence = cd_ratios_merged.iter().map(|&(_, v)| v).fold(0.0, f64::max);
            if best_coherence >= 0.5 && tested.contains(&"ascii") && tested.contains(&"utf_8") {
                definitive_match_found = true;
                definitive_target_languages.extend_from_slice(target_languages);
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let well_below = decoded_len.is_some_and(|d| (d as f64) < length as f64 * 0.98);
        if !mb_definitive_match_found
            && is_multi_byte_decoder
            && multi_byte_bonus
            && well_below
            && !matches!(
                encoding,
                "utf_8"
                    | "utf_8_sig"
                    | "utf_16"
                    | "utf_16_be"
                    | "utf_16_le"
                    | "utf_32"
                    | "utf_32_be"
                    | "utf_32_le"
                    | "utf_7"
            )
            && tested.contains(&"ascii")
            && tested.contains(&"utf_8")
        {
            mb_definitive_match_found = true;
        }
        if Some(encoding) == sig_encoding {
            return results.take(encoding);
        }
    }
    if results.results.is_empty() {
        let fallback = fallback_specified.or(fallback_u8).or(fallback_ascii);
        if let Some(fallback) = fallback {
            results.append(fallback, sequences);
        }
    }
    results.best(sequences)
}

/// `charset_normalizer.detect(sequences)["encoding"]`, the value of
/// requests' `Response.apparent_encoding`, with the Python codec behind it.
pub(crate) fn detect(sequences: &[u8]) -> Option<(String, &'static str)> {
    let best = from_bytes_best(sequences)?;
    let codec =
        if best.encoding == "utf_8" && best.has_sig_or_bom { "utf_8_sig" } else { best.encoding };
    let name = CHARDET_CORRESPONDENCE.iter().find(|(k, _)| *k == codec).map_or(codec, |(_, v)| v);
    Some((name.to_owned(), codec))
}

/// `codecs.lookup(label)` for a text codec this port decodes: Python's
/// name normalization and `encodings.aliases`. `None` is a `LookupError`
/// (and the codecs this port lacks: `idna`, `punycode`, the escape codecs
/// and Windows' `mbcs`/`oem`).
pub(crate) fn lookup(label: &str) -> Option<&'static str> {
    // `_PyCodec_Lookup` lower-cases and turns spaces into underscores;
    // `normalize_encoding` collapses other punctuation into one `_`.
    let lowered = label.to_lowercase().replace(' ', "_");
    let mut norm = String::new();
    let mut punct = false;
    for c in lowered.chars() {
        if c.is_alphanumeric() || c == '.' {
            if punct && !norm.is_empty() {
                norm.push('_');
            }
            if c.is_ascii() {
                norm.push(c);
            }
            punct = false;
        } else {
            punct = true;
        }
    }
    let alias = |name: &str| {
        tables::sbcs::PY_ALIASES
            .binary_search_by(|(k, _)| (*k).cmp(name))
            .ok()
            .map(|i| tables::sbcs::PY_ALIASES[i].1)
    };
    let aliased = alias(&norm).or_else(|| alias(&norm.replace('.', "_")));
    let candidates = aliased.into_iter().map(str::to_owned).chain(std::iter::once(norm));
    for name in candidates {
        if name.is_empty() || name.contains('.') {
            continue;
        }
        if let Some(codec) = static_name(&name) {
            return Some(codec);
        }
    }
    None
}

/// The `'static` name of a codec this port decodes.
fn static_name(name: &str) -> Option<&'static str> {
    const UTF: [&str; 10] = [
        "utf_8",
        "utf_8_sig",
        "utf_16",
        "utf_16_le",
        "utf_16_be",
        "utf_32",
        "utf_32_le",
        "utf_32_be",
        "utf_7",
        "hz",
    ];
    const ISO2022: [&str; 7] = [
        "iso2022_jp",
        "iso2022_jp_1",
        "iso2022_jp_2",
        "iso2022_jp_2004",
        "iso2022_jp_3",
        "iso2022_jp_ext",
        "iso2022_kr",
    ];
    UTF.iter()
        .chain(ISO2022.iter())
        .copied()
        .chain(tables::sbcs::SBCS.iter().map(|(n, _)| *n))
        .chain(tables::mbcs::TRIES.iter().map(|t| t.name))
        .find(|n| *n == name)
}
