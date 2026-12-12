//! `spacy/tokenizer.pyx` (spaCy 3.8.21): whitespace splitting, special
//! cases, prefix/suffix/infix splitting, `token_match`/`url_match` and the
//! final special-case pass of the `PhraseMatcher` (`_apply_special_cases`).
//!
//! The tokenizer's cache is not ported: it only stores results that a fresh
//! run reproduces (entries are never written while a special case was hit,
//! and the one entry left over from building the special-case matcher is for
//! a string that is itself a special case, which is looked up first).

use std::collections::{BTreeMap, HashMap, HashSet};

use fancy_regex::Regex;
use langchain_core::Result;

use super::char_classes::{
    english_infixes, infix_expression, prefix_expression, suffix_expression, tokenizer_prefixes,
    tokenizer_suffixes,
};
use super::exceptions::{english_tokenizer_exceptions, url_match_expression};
use crate::pyregex;

/// One token: its text and whether a single space follows it
/// (`TokenC.spacy`), and the `NORM` a special case gives it (`TokenC.norm`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Token {
    pub(super) text: String,
    pub(super) spacy: bool,
    pub(super) norm: Option<String>,
}

fn token(text: &str) -> Token {
    Token { text: text.to_owned(), spacy: false, norm: None }
}

/// One token of a special case: its `ORTH` and `NORM`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SpecialToken {
    pub(super) orth: String,
    pub(super) norm: Option<String>,
}

impl SpecialToken {
    fn token(&self) -> Token {
        Token { text: self.orth.clone(), spacy: false, norm: self.norm.clone() }
    }
}

/// The settings a pipeline directory's `tokenizer` file holds: Python `re`
/// patterns (absent ones never match) and the special cases.
#[cfg_attr(not(feature = "spacy-models"), allow(dead_code))]
#[derive(Debug, Default)]
pub(super) struct TokenizerData {
    pub(super) prefix_search: Option<String>,
    pub(super) suffix_search: Option<String>,
    pub(super) infix_finditer: Option<String>,
    pub(super) token_match: Option<String>,
    pub(super) url_match: Option<String>,
    pub(super) faster_heuristics: bool,
    pub(super) exceptions: BTreeMap<String, Vec<SpecialToken>>,
}

/// The English tokenizer of `spacy.blank("en")` / `English()`.
#[derive(Debug)]
pub(super) struct Tokenizer {
    prefix: Option<Regex>,
    suffix: Option<Regex>,
    infix: Option<Regex>,
    token: Option<Regex>,
    url: Option<Regex>,
    faster_heuristics: bool,
    /// `_specials` / `_rules`: special-case string to its tokens.
    specials: HashMap<String, Vec<SpecialToken>>,
    /// `_special_matcher`: the token texts of each special case that
    /// contains an affix, an infix or a space, tokenized without special
    /// cases, keyed by their first token.
    matcher: HashMap<String, Vec<Vec<String>>>,
}

impl Tokenizer {
    /// `create_tokenizer()(English())`.
    pub(super) fn english() -> Result<Self> {
        let prefix = pyregex::compile(&prefix_expression(&tokenizer_prefixes()))?;
        let suffix = pyregex::compile(&suffix_expression(&tokenizer_suffixes()))?;
        let infix = pyregex::compile(&infix_expression(&english_infixes()))?;
        let url = pyregex::compile(&url_match_expression())?;
        let mut tokenizer = Self {
            prefix: Some(prefix),
            suffix: Some(suffix),
            infix: Some(infix),
            token: None,
            url: Some(url),
            faster_heuristics: true,
            specials: HashMap::new(),
            matcher: HashMap::new(),
        };
        // `_load_special_cases`: `sorted(special_cases.items())`.
        for (chunk, substrings) in english_tokenizer_exceptions() {
            let substrings =
                substrings.into_iter().map(|orth| SpecialToken { orth, norm: None }).collect();
            tokenizer.add_special_case(chunk, substrings)?;
        }
        Ok(tokenizer)
    }

    /// `Tokenizer.from_bytes`: the settings of a pipeline directory.
    #[cfg_attr(not(feature = "spacy-models"), allow(dead_code))]
    pub(super) fn from_data(data: TokenizerData) -> Result<Self> {
        let search = |pattern: &Option<String>| {
            pattern.as_deref().map(|p| pyregex::compile(&python_classes(p))).transpose()
        };
        // `re.compile(pattern).match`
        let anchored = |pattern: &Option<String>| {
            pattern
                .as_deref()
                .map(|p| pyregex::compile(&format!(r"\A(?:{})", python_classes(p))))
                .transpose()
        };
        let mut tokenizer = Self {
            prefix: search(&data.prefix_search)?,
            suffix: search(&data.suffix_search)?,
            infix: search(&data.infix_finditer)?,
            token: anchored(&data.token_match)?,
            url: anchored(&data.url_match)?,
            faster_heuristics: data.faster_heuristics,
            specials: HashMap::new(),
            matcher: HashMap::new(),
        };
        for (chunk, substrings) in data.exceptions {
            tokenizer.add_special_case(chunk, substrings)?;
        }
        Ok(tokenizer)
    }

    /// `add_special_case`.
    fn add_special_case(&mut self, string: String, substrings: Vec<SpecialToken>) -> Result<()> {
        self.specials.insert(string.clone(), substrings);
        if !self.faster_heuristics
            || self.find_prefix(&string)? != 0
            || !self.find_infix(&string)?.is_empty()
            || self.find_suffix(&string)? != 0
            || string.contains(' ')
        {
            let pattern: Vec<String> =
                self.tokenize_affixes(&string, false)?.into_iter().map(|t| t.text).collect();
            if let Some(first) = pattern.first() {
                self.matcher.entry(first.clone()).or_default().push(pattern);
            }
        }
        Ok(())
    }

    /// `find_prefix`: the length in bytes of the prefix match (it starts at
    /// 0, so bytes and characters agree on where it ends).
    fn find_prefix(&self, string: &str) -> Result<usize> {
        let Some(prefix) = &self.prefix else { return Ok(0) };
        Ok(prefix.find(string).map_err(|e| regex_error(&e))?.map_or(0, |m| m.end() - m.start()))
    }

    /// `find_suffix`: the length in characters of the suffix match.
    fn find_suffix(&self, string: &str) -> Result<usize> {
        let Some(suffix) = &self.suffix else { return Ok(0) };
        Ok(suffix
            .find(string)
            .map_err(|e| regex_error(&e))?
            .map_or(0, |m| m.as_str().chars().count()))
    }

    /// `find_infix`: the `(start, end)` byte offsets of the infix matches.
    fn find_infix(&self, string: &str) -> Result<Vec<(usize, usize)>> {
        let Some(infix) = &self.infix else { return Ok(Vec::new()) };
        Ok(pyregex::python_matches(infix, string)?.iter().map(|m| (m.start, m.end)).collect())
    }

    fn url_match(&self, string: &str) -> Result<bool> {
        self.url.as_ref().map_or(Ok(false), |url| pyregex::search(url, string))
    }

    fn token_match(&self, string: &str) -> Result<bool> {
        self.token.as_ref().map_or(Ok(false), |token| pyregex::search(token, string))
    }

    /// `__call__`: `_tokenize_affixes` then `_apply_special_cases`.
    pub(super) fn tokenize(&self, string: &str) -> Result<Vec<Token>> {
        let tokens = self.tokenize_affixes(string, true)?;
        Ok(self.apply_special_cases(tokens))
    }

    /// `_tokenize_affixes`: split on whitespace transitions, dropping single
    /// spaces (recorded as `spacy`), and tokenize each span.
    fn tokenize_affixes(&self, string: &str, with_special_cases: bool) -> Result<Vec<Token>> {
        let mut doc: Vec<Token> = Vec::new();
        let Some(first) = string.chars().next() else {
            return Ok(doc);
        };
        let mut start = 0;
        let mut in_ws = crate::py_str::is_space(first);
        for (i, uc) in string.char_indices() {
            if crate::py_str::is_space(uc) != in_ws {
                if start < i {
                    self.tokenize_span(&mut doc, &string[start..i], with_special_cases)?;
                }
                if uc == ' ' {
                    if let Some(last) = doc.last_mut() {
                        last.spacy = true;
                    }
                    start = i + 1;
                } else {
                    start = i;
                }
                in_ws = !in_ws;
            }
        }
        if start < string.len() {
            self.tokenize_span(&mut doc, &string[start..], with_special_cases)?;
            if let Some(last) = doc.last_mut() {
                last.spacy = string.ends_with(' ') && !in_ws;
            }
        }
        Ok(doc)
    }

    /// `_try_specials_and_cache` (special cases only) then `_tokenize`.
    fn tokenize_span(
        &self,
        doc: &mut Vec<Token>,
        span: &str,
        with_special_cases: bool,
    ) -> Result<()> {
        if self.push_special(doc, span, with_special_cases) {
            return Ok(());
        }
        let mut prefixes = Vec::new();
        let mut suffixes = Vec::new();
        let rest = self.split_affixes(span, &mut prefixes, &mut suffixes, with_special_cases)?;
        self.attach_tokens(doc, rest, &prefixes, &suffixes, with_special_cases)
    }

    fn is_special(&self, string: &str, with_special_cases: bool) -> bool {
        with_special_cases && self.specials.contains_key(string)
    }

    fn push_special(&self, doc: &mut Vec<Token>, string: &str, with_special_cases: bool) -> bool {
        if !with_special_cases {
            return false;
        }
        match self.specials.get(string) {
            Some(orths) => {
                doc.extend(orths.iter().map(SpecialToken::token));
                true
            }
            None => false,
        }
    }

    /// `_split_affixes`.
    fn split_affixes<'s>(
        &self,
        mut string: &'s str,
        prefixes: &mut Vec<&'s str>,
        suffixes: &mut Vec<&'s str>,
        with_special_cases: bool,
    ) -> Result<&'s str> {
        let mut last_size = 0;
        while !string.is_empty() && string.chars().count() != last_size {
            if self.token_match(string)? {
                break;
            }
            if self.is_special(string, with_special_cases) {
                break;
            }
            last_size = string.chars().count();
            let pre_len = self.find_prefix(string)?;
            let (prefix, minus_pre) = string.split_at(pre_len);
            if pre_len != 0
                && !minus_pre.is_empty()
                && self.is_special(minus_pre, with_special_cases)
            {
                string = minus_pre;
                prefixes.push(prefix);
                break;
            }
            let suf_chars = self.find_suffix(minus_pre)?;
            let suf_len = string
                .char_indices()
                .rev()
                .nth(suf_chars.wrapping_sub(1))
                .map_or(0, |(i, _)| string.len() - i);
            let suf_len = if suf_chars == 0 { 0 } else { suf_len };
            let (minus_suf, suffix) = string.split_at(string.len() - suf_len);
            if suf_len != 0
                && !minus_suf.is_empty()
                && self.is_special(minus_suf, with_special_cases)
            {
                string = minus_suf;
                suffixes.push(suffix);
                break;
            }
            if pre_len != 0 && suf_len != 0 && pre_len + suf_len <= string.len() {
                string = &string[pre_len..string.len() - suf_len];
                prefixes.push(prefix);
                suffixes.push(suffix);
            } else if pre_len != 0 {
                string = minus_pre;
                prefixes.push(prefix);
            } else if suf_len != 0 {
                string = minus_suf;
                suffixes.push(suffix);
            }
        }
        Ok(string)
    }

    /// `_attach_tokens`.
    fn attach_tokens(
        &self,
        doc: &mut Vec<Token>,
        string: &str,
        prefixes: &[&str],
        suffixes: &[&str],
        with_special_cases: bool,
    ) -> Result<()> {
        doc.extend(prefixes.iter().map(|p| token(p)));
        if !string.is_empty() {
            if self.push_special(doc, string, with_special_cases) {
                // special case
            } else if self.token_match(string)? || self.url_match(string)? {
                doc.push(token(string));
            } else {
                let matches = self.find_infix(string)?;
                if matches.is_empty() {
                    doc.push(token(string));
                } else {
                    let mut start = 0;
                    let start_before_infixes = start;
                    for (infix_start, infix_end) in matches {
                        if infix_start == start_before_infixes {
                            continue;
                        }
                        if infix_start != start {
                            doc.push(token(&string[start..infix_start]));
                        }
                        if infix_start != infix_end {
                            doc.push(token(&string[infix_start..infix_end]));
                        }
                        start = infix_end;
                    }
                    if start < string.len() {
                        doc.push(token(&string[start..]));
                    }
                }
            }
        }
        doc.extend(suffixes.iter().rev().map(|s| token(s)));
        Ok(())
    }

    /// `_apply_special_cases`: find the matcher's patterns in the token
    /// sequence, keep the longest (then leftmost) non-overlapping ones and
    /// replace those whose text is a special case by its tokens.
    fn apply_special_cases(&self, doc: Vec<Token>) -> Vec<Token> {
        // `PhraseMatcher.find_matches` over ORTH.
        let mut matches: Vec<(usize, usize)> = Vec::new();
        for (i, tok) in doc.iter().enumerate() {
            let Some(patterns) = self.matcher.get(&tok.text) else { continue };
            for pattern in patterns {
                let end = i + pattern.len();
                if end <= doc.len() && doc[i..end].iter().zip(pattern).all(|(t, p)| &t.text == p) {
                    matches.push((i, end));
                }
            }
        }
        if matches.is_empty() {
            return doc;
        }
        // `_filter_special_spans`: sort by (length, -start), walk from the
        // longest/leftmost, skipping spans whose first or last token is seen.
        matches.sort_by(|a, b| (a.1 - a.0).cmp(&(b.1 - b.0)).then(b.0.cmp(&a.0)));
        let mut seen: HashSet<usize> = HashSet::new();
        let mut filtered: Vec<(usize, usize)> = Vec::new();
        for &(start, end) in matches.iter().rev() {
            if !seen.contains(&start) && !seen.contains(&(end - 1)) {
                filtered.push((start, end));
            }
            seen.extend(start..end);
        }
        filtered.sort_by_key(|span| span.0);
        // `_prepare_special_spans` + `_retokenize_special_spans`.
        let spans: HashMap<usize, usize> = filtered.into_iter().collect();
        let mut out = Vec::with_capacity(doc.len());
        let mut i = 0;
        while i < doc.len() {
            let Some(&end) = spans.get(&i) else {
                out.push(doc[i].clone());
                i += 1;
                continue;
            };
            // `Span.text`: the tokens with their whitespace, minus the last
            // token's trailing space.
            let mut text = String::new();
            for (k, t) in doc[i..end].iter().enumerate() {
                text.push_str(&t.text);
                if t.spacy && k + 1 < end - i {
                    text.push(' ');
                }
            }
            match self.specials.get(&text) {
                Some(orths) if !orths.is_empty() => {
                    let final_spacy = doc[end - 1].spacy;
                    out.extend(orths.iter().map(SpecialToken::token));
                    if let Some(last) = out.last_mut() {
                        last.spacy = final_spacy;
                    }
                }
                _ => out.extend(doc[i..end].iter().cloned()),
            }
            i = end;
        }
        out
    }
}

/// Spells out the classes that Python's `re` and the Rust engine define
/// differently: `\w` is `str.isalnum()` or `_`, and `\s` includes
/// U+001C..U+001F.
#[cfg_attr(not(feature = "spacy-models"), allow(dead_code))]
fn python_classes(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    let mut chars = pattern.chars();
    let mut in_class = false;
    let mut class_start = false;
    while let Some(c) = chars.next() {
        if c == '\\' {
            class_start = false;
            match chars.next() {
                Some('w') if in_class => out.push_str(r"\p{L}\p{N}_"),
                Some('w') => out.push_str(r"[\p{L}\p{N}_]"),
                Some('W') if !in_class => out.push_str(r"[^\p{L}\p{N}_]"),
                Some('s') if in_class => out.push_str(r"\s\x{1c}-\x{1f}"),
                Some('s') => out.push_str(r"[\s\x{1c}-\x{1f}]"),
                Some('S') if !in_class => out.push_str(r"[^\s\x{1c}-\x{1f}]"),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
            continue;
        }
        if in_class {
            if c == ']' && !class_start {
                in_class = false;
            }
            class_start = class_start && c == '^';
        } else if c == '[' {
            in_class = true;
            class_start = true;
        }
        out.push(c);
    }
    out
}

fn regex_error(e: &fancy_regex::Error) -> langchain_core::Error {
    langchain_core::Error::InvalidInput(format!("regular expression failed: {e}"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn serialized_settings_tokenize_like_the_defaults() {
        let english = Tokenizer::english().unwrap();
        let loaded = Tokenizer::from_data(TokenizerData {
            prefix_search: Some(prefix_expression(&tokenizer_prefixes())),
            suffix_search: Some(suffix_expression(&tokenizer_suffixes())),
            infix_finditer: Some(infix_expression(&english_infixes())),
            token_match: None,
            // As Python writes it, with `\w` and `\S`.
            url_match: Some(format!("(?u){}", super::super::exceptions::url_pattern())),
            faster_heuristics: true,
            exceptions: english_tokenizer_exceptions()
                .into_iter()
                .map(|(chunk, orths)| {
                    let tokens = orths
                        .into_iter()
                        .map(|orth| SpecialToken { norm: Some(orth.to_lowercase()), orth })
                        .collect();
                    (chunk, tokens)
                })
                .collect(),
        })
        .unwrap();
        for text in [
            "He said \"Hi.\" Don't! I'm sure y'all can't.",
            "Visit https://example.com/a.b?x=1. (e.g. 10a.m.) well-known  3+4 5\u{b0}C.",
            "\u{201c}Let\u{2019}s go to N.Y.!\u{201d}\n\nMail john.doe@example.com.",
        ] {
            let tokens = loaded.tokenize(text).unwrap();
            let plain: Vec<_> = tokens.iter().map(|t| Token { norm: None, ..t.clone() }).collect();
            assert_eq!(plain, english.tokenize(text).unwrap());
        }
        let norms: Vec<_> =
            loaded.tokenize("Don't go").unwrap().into_iter().map(|t| t.norm).collect();
        assert_eq!(norms, [Some("do".to_owned()), Some("n't".to_owned()), None]);
    }
}
