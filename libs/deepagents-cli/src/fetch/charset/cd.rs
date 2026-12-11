//! `charset_normalizer.cd`: coherence with the languages' letter
//! frequencies.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::md::{char_info, is_suspiciously_successive_range, py_round};
use super::py_sum;
use super::tables::constants::{FREQUENCIES, TOO_SMALL_SEQUENCE};

/// `(language, ratio)` pairs.
pub(crate) type CoherenceMatches = Vec<(&'static str, f64)>;

struct Language {
    name: &'static str,
    characters: Vec<char>,
    rank: HashMap<char, usize>,
    have_accents: bool,
    pure_latin: bool,
}

fn languages() -> &'static [Language] {
    static LANGUAGES: OnceLock<Vec<Language>> = OnceLock::new();
    LANGUAGES.get_or_init(|| {
        FREQUENCIES
            .iter()
            .map(|&(name, characters, have_accents, pure_latin)| {
                let characters: Vec<char> = characters.chars().collect();
                let mut rank = HashMap::new();
                for (i, &c) in characters.iter().enumerate() {
                    rank.entry(c).or_insert(i);
                }
                Language { name, characters, rank, have_accents, pure_latin }
            })
            .collect()
    })
}

fn language(name: &str) -> Option<&'static Language> {
    languages().iter().find(|l| l.name == name)
}

/// `alphabet_languages`.
fn alphabet_languages(characters: &[char], ignore_non_latin: bool) -> Vec<&'static str> {
    let source_have_accents = characters.iter().any(|&c| char_info(c).accentuated());
    let mut found: Vec<(&'static str, f64)> = Vec::new();
    for language in languages() {
        if ignore_non_latin && !language.pure_latin {
            continue;
        }
        if !language.have_accents && source_have_accents {
            continue;
        }
        let character_count = language.characters.len();
        let matches = language.rank.keys().filter(|c| characters.contains(c)).count();
        #[allow(clippy::cast_precision_loss)]
        let ratio = matches as f64 / character_count as f64;
        if ratio >= 0.2 {
            found.push((language.name, ratio));
        }
    }
    found.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    found.into_iter().map(|(name, _)| name).collect()
}

/// `characters_popularity_compare`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn characters_popularity_compare(language: &Language, ordered_characters: &[char]) -> f64 {
    let mut approved = 0usize;
    let ordered_count = ordered_characters.len();
    let target_count = language.characters.len();
    let large_alphabet = target_count > 26;
    let large_alphabet_threshold = target_count as f64 / 3.0;
    let expected_projection_ratio = target_count as f64 / ordered_count as f64;
    let mut common_lr = Vec::new();
    let mut common_orr = Vec::new();
    for (popularity_rank, c) in ordered_characters.iter().enumerate() {
        if let Some(&rank) = language.rank.get(c) {
            common_lr.push(rank);
            common_orr.push(popularity_rank);
        }
    }
    for (&rank_in_language, &rank) in common_lr.iter().zip(&common_orr) {
        let projection = (rank as f64 * expected_projection_ratio) as i64;
        let distance = (projection - rank_in_language as i64).abs();
        if !large_alphabet && distance > 4 {
            continue;
        }
        if large_alphabet && (distance as f64) < large_alphabet_threshold {
            approved += 1;
            continue;
        }
        if rank_in_language == 0 {
            approved += 1;
            continue;
        }
        let after_len = target_count - rank_in_language;
        let mut before = 0usize;
        let mut after = 0usize;
        for (&lr, &orr) in common_lr.iter().zip(&common_orr) {
            if lr < rank_in_language {
                if orr < rank {
                    before += 1;
                    if 5 * before >= 2 * rank_in_language {
                        approved += 1;
                        break;
                    }
                }
            } else if orr >= rank {
                after += 1;
                if 5 * after >= 2 * after_len {
                    approved += 1;
                    break;
                }
            }
        }
    }
    approved as f64 / ordered_count as f64
}

/// `alpha_unicode_split`: the letters, one lower-cased string per layer.
fn alpha_unicode_split(sequence: &[char]) -> Vec<Vec<char>> {
    let none = u16::try_from(super::tables::chars::RANGES.len()).unwrap_or(u16::MAX);
    let mut layers: Vec<(u16, String)> = Vec::new();
    let mut single_layer_key: Option<u16> = None;
    let mut multi_layer = false;
    let mut prev_range: Option<u16> = None;
    let mut prev_target: Option<usize> = None;
    for &c in sequence {
        let info = char_info(c);
        if !info.alpha() {
            continue;
        }
        let range = info.range;
        if range == none {
            continue;
        }
        if Some(range) == prev_range {
            if let Some(target) = prev_target {
                layers[target].1.push(c);
            }
            continue;
        }
        let mut target_range = None;
        if multi_layer {
            target_range = layers
                .iter()
                .map(|(r, _)| *r)
                .find(|&discovered| !is_suspiciously_successive_range(discovered, range));
        } else if let Some(key) = single_layer_key
            && !is_suspiciously_successive_range(key, range)
        {
            target_range = Some(key);
        }
        let target_range = target_range.unwrap_or(range);
        let index = match layers.iter().position(|(r, _)| *r == target_range) {
            Some(index) => index,
            None => {
                layers.push((target_range, String::new()));
                if single_layer_key.is_none() {
                    single_layer_key = Some(target_range);
                } else {
                    multi_layer = true;
                }
                layers.len() - 1
            }
        };
        layers[index].1.push(c);
        prev_range = Some(range);
        prev_target = Some(index);
    }
    layers.into_iter().map(|(_, s)| s.to_lowercase().chars().collect()).collect()
}

/// `merge_coherence_ratios`.
pub(crate) fn merge_coherence_ratios(results: &[CoherenceMatches]) -> CoherenceMatches {
    let mut per_language: Vec<(&'static str, Vec<f64>)> = Vec::new();
    for result in results {
        for &(language, ratio) in result {
            match per_language.iter_mut().find(|(l, _)| *l == language) {
                Some((_, ratios)) => ratios.push(ratio),
                None => per_language.push((language, vec![ratio])),
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let mut merged: CoherenceMatches = per_language
        .into_iter()
        .map(|(language, ratios)| (language, py_round(py_sum(&ratios) / ratios.len() as f64, 4)))
        .collect();
    merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    merged
}

/// `filter_alt_coherence_matches`.
fn filter_alt_coherence_matches(results: CoherenceMatches) -> CoherenceMatches {
    let mut index: Vec<(String, Vec<f64>)> = Vec::new();
    for &(language, ratio) in &results {
        let name = language.replace('\u{2014}', "");
        match index.iter_mut().find(|(l, _)| *l == name) {
            Some((_, ratios)) => ratios.push(ratio),
            None => index.push((name, vec![ratio])),
        }
    }
    if !index.iter().any(|(_, ratios)| ratios.len() > 1) {
        return results;
    }
    index
        .into_iter()
        .map(|(name, ratios)| {
            let max = ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            // The em-dash-less name is a FREQUENCIES key too.
            let name = language(&name).map_or("", |l| l.name);
            (name, max)
        })
        .collect()
}

/// `coherence_ratio(decoded_sequence, threshold, lg_inclusion)`.
pub(crate) fn coherence_ratio(
    sequence: &[char],
    threshold: f64,
    lg_inclusion: &[&'static str],
) -> CoherenceMatches {
    let mut results: CoherenceMatches = Vec::new();
    let mut ignore_non_latin = false;
    let mut sufficient_match_count = 0;
    let mut inclusion: Vec<&'static str> = lg_inclusion.to_vec();
    if let Some(i) = inclusion.iter().position(|&l| l == "Latin Based") {
        ignore_non_latin = true;
        inclusion.remove(i);
    }
    for layer in alpha_unicode_split(sequence) {
        let mut counts: Vec<(char, usize)> = Vec::new();
        let mut positions: HashMap<char, usize> = HashMap::new();
        for &c in &layer {
            match positions.get(&c) {
                Some(&i) => counts[i].1 += 1,
                None => {
                    positions.insert(c, counts.len());
                    counts.push((c, 1));
                }
            }
        }
        if layer.len() <= TOO_SMALL_SEQUENCE {
            continue;
        }
        counts.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let ordered: Vec<char> = counts.iter().map(|&(c, _)| c).collect();
        let candidates = if inclusion.is_empty() {
            alphabet_languages(&ordered, ignore_non_latin)
        } else {
            inclusion.clone()
        };
        for name in candidates {
            let Some(language) = language(name) else { continue };
            let ratio = characters_popularity_compare(language, &ordered);
            if ratio < threshold {
                continue;
            } else if ratio >= 0.8 {
                sufficient_match_count += 1;
            }
            results.push((language.name, py_round(ratio, 4)));
            if sufficient_match_count >= 3 {
                break;
            }
        }
    }
    let mut filtered = filter_alt_coherence_matches(results);
    filtered.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    filtered
}
