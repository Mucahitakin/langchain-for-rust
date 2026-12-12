//! Lexeme attributes as spaCy computes them (`spacy/lang/lex_attrs.py`,
//! `Vocab._new_lexeme`, `Token.get_struct_attr`) and `Doc.to_array` for
//! the attributes the embedding layers read.

use std::collections::HashMap;

use langchain_core::Result;
use unicode_general_category::{GeneralCategory as G, get_general_category};

use super::hash::string_id;
use super::msgpack::config_error;

/// The characters other than `Nd` that Python's `str.isdigit` accepts
/// (`Numeric_Type=Digit`), from `unicodedata` 16.0.0.
const OTHER_DIGITS: &[(u32, u32)] = &[
    (0xB2, 0xB3),
    (0xB9, 0xB9),
    (0x1369, 0x1371),
    (0x19DA, 0x19DA),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2460, 0x2468),
    (0x2474, 0x247C),
    (0x2488, 0x2490),
    (0x24EA, 0x24EA),
    (0x24F5, 0x24FD),
    (0x24FF, 0x24FF),
    (0x2776, 0x277E),
    (0x2780, 0x2788),
    (0x278A, 0x2792),
    (0x10A40, 0x10A43),
    (0x10E60, 0x10E68),
    (0x11052, 0x1105A),
    (0x1F100, 0x1F10A),
];

/// Python's `str.isalpha` for one character (`L*` categories).
pub(super) fn py_isalpha(c: char) -> bool {
    matches!(
        get_general_category(c),
        G::UppercaseLetter
            | G::LowercaseLetter
            | G::TitlecaseLetter
            | G::ModifierLetter
            | G::OtherLetter
    )
}

/// Python's `str.isdigit` for one character.
pub(super) fn py_isdigit(c: char) -> bool {
    if get_general_category(c) == G::DecimalNumber {
        return true;
    }
    let u = u32::from(c);
    OTHER_DIGITS.iter().any(|&(a, b)| (a..=b).contains(&u))
}

/// Python's `str.isspace` for one character.
pub(super) fn py_isspace(c: char) -> bool {
    crate::py_str::is_space(c)
}

/// `lex_attrs.word_shape`.
pub(super) fn word_shape(text: &str) -> String {
    if text.chars().count() >= 100 {
        return "LONG".to_owned();
    }
    let mut shape = String::new();
    let mut last: Option<char> = None;
    let mut seq = 0;
    for c in text.chars() {
        let shape_char = if py_isalpha(c) {
            if c.is_uppercase() { 'X' } else { 'x' }
        } else if py_isdigit(c) {
            'd'
        } else {
            c
        };
        if Some(shape_char) == last {
            seq += 1;
        } else {
            seq = 0;
            last = Some(shape_char);
        }
        if seq < 4 {
            shape.push(shape_char);
        }
    }
    shape
}

/// `lex_attrs.prefix`: `string[0]`.
fn prefix(text: &str) -> String {
    text.chars().next().map(String::from).unwrap_or_default()
}

/// `lex_attrs.suffix`: `string[-3:]`.
fn suffix(text: &str) -> String {
    let n = text.chars().count();
    text.chars().skip(n.saturating_sub(3)).collect()
}

/// `spacy.lang.norm_exceptions.BASE_NORMS`.
const BASE_NORMS: &[(&str, &str)] = &[
    ("'s", "'s"),
    ("'S", "'s"),
    ("\u{2019}s", "'s"),
    ("\u{2019}S", "'s"),
    ("\u{2019}", "'"),
    ("\u{2018}", "'"),
    ("\u{b4}", "'"),
    ("`", "'"),
    ("\u{201d}", "\""),
    ("\u{201c}", "\""),
    ("''", "\""),
    ("``", "\""),
    ("\u{b4}\u{b4}", "\""),
    ("\u{201e}", "\""),
    ("\u{bb}", "\""),
    ("\u{ab}", "\""),
    ("\u{2018}\u{2018}", "\""),
    ("\u{2019}\u{2019}", "\""),
    ("\u{ff1f}", "?"),
    ("\u{ff01}", "!"),
    ("\u{ff0c}", ","),
    ("\u{ff1b}", ";"),
    ("\u{ff1a}", ":"),
    ("\u{3002}", "."),
    ("\u{964}", "."),
    ("\u{2026}", "..."),
    ("\u{2014}", "-"),
    ("\u{2013}", "-"),
    ("--", "-"),
    ("---", "-"),
    ("\u{2014}\u{2014}", "-"),
    ("\u{20ac}", "$"),
    ("\u{a3}", "$"),
    ("\u{a5}", "$"),
    ("\u{e3f}", "$"),
    ("US$", "$"),
    ("C$", "$"),
    ("A$", "$"),
    ("\u{20ba}", "$"),
    ("\u{20b9}", "$"),
    ("\u{9f3}", "$"),
    ("\u{20a9}", "$"),
    ("Mex$", "$"),
    ("\u{20a3}", "$"),
    ("E\u{a3}", "$"),
];

/// The vocab's lexeme-norm lookups (`lexeme_norm` from `vocab/lookups.bin`,
/// keyed by string id).
#[derive(Debug, Default, Clone)]
pub(super) struct Vocab {
    pub(super) lexeme_norm: HashMap<u64, String>,
}

impl Vocab {
    /// `lex_attr_getters[NORM]`: `lexeme_norm`, then `BASE_NORMS`, then
    /// `lower`.
    pub(super) fn lex_norm(&self, text: &str) -> String {
        if let Some(norm) = self.lexeme_norm.get(&string_id(text)) {
            return norm.clone();
        }
        if let Some((_, norm)) = BASE_NORMS.iter().find(|(k, _)| *k == text) {
            return (*norm).to_owned();
        }
        text.to_lowercase()
    }
}

/// A token attribute `Doc.to_array` can extract (`spacy.attrs` ids).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Attr {
    Orth,
    Lower,
    Norm,
    Shape,
    Prefix,
    Suffix,
    Length,
    Spacy,
    IsAlpha,
    IsAscii,
    IsDigit,
    IsLower,
    IsPunct,
    IsSpace,
    IsTitle,
    IsUpper,
}

impl Attr {
    /// `intify_attr` for the attribute names a config can list.
    pub(super) fn parse(name: &str) -> Result<Self> {
        Ok(match name.to_uppercase().as_str() {
            "ORTH" => Self::Orth,
            "LOWER" => Self::Lower,
            "NORM" => Self::Norm,
            "SHAPE" => Self::Shape,
            "PREFIX" => Self::Prefix,
            "SUFFIX" => Self::Suffix,
            "LENGTH" => Self::Length,
            "SPACY" => Self::Spacy,
            "IS_ALPHA" => Self::IsAlpha,
            "IS_ASCII" => Self::IsAscii,
            "IS_DIGIT" => Self::IsDigit,
            "IS_LOWER" => Self::IsLower,
            "IS_PUNCT" => Self::IsPunct,
            "IS_SPACE" => Self::IsSpace,
            "IS_TITLE" => Self::IsTitle,
            "IS_UPPER" => Self::IsUpper,
            _ => return Err(config_error(format!("unsupported token attribute {name:?}"))),
        })
    }
}

/// Python's `str.islower` / `str.isupper` / `str.istitle`.
fn py_cased(text: &str) -> (bool, bool, bool) {
    let has_lower = text.chars().any(char::is_lowercase);
    let has_upper = text.chars().any(|c| c.is_uppercase() || is_titlecase(c));
    let is_lower = has_lower && !has_upper;
    let is_upper = text.chars().any(char::is_uppercase)
        && !text.chars().any(|c| c.is_lowercase() || is_titlecase(c));
    let mut title = false;
    let mut previous_cased = false;
    let mut ok = true;
    for c in text.chars() {
        if c.is_uppercase() || is_titlecase(c) {
            if previous_cased {
                ok = false;
                break;
            }
            previous_cased = true;
            title = true;
        } else if c.is_lowercase() {
            if !previous_cased {
                ok = false;
                break;
            }
            previous_cased = true;
            title = true;
        } else {
            previous_cased = false;
        }
    }
    (is_lower, is_upper, ok && title)
}

fn is_titlecase(c: char) -> bool {
    get_general_category(c) == G::TitlecaseLetter
}

/// `lex_attrs.is_punct`: every character is in a `P*` category.
pub(super) fn is_punct_text(text: &str) -> bool {
    text.chars().all(|c| {
        matches!(
            get_general_category(c),
            G::ConnectorPunctuation
                | G::DashPunctuation
                | G::OpenPunctuation
                | G::ClosePunctuation
                | G::InitialPunctuation
                | G::FinalPunctuation
                | G::OtherPunctuation
        )
    })
}

/// One token as the embedding layers see it: its text, the norm the
/// tokenizer set (special cases) and whether a space follows.
#[derive(Debug, Clone, Copy)]
pub(super) struct TokenView<'a> {
    pub(super) text: &'a str,
    pub(super) norm: Option<&'a str>,
    pub(super) spacy: bool,
}

/// `Doc.to_array([attr])` for one token (`Token.get_struct_attr`, falling
/// back to the lexeme).
pub(super) fn token_attr(vocab: &Vocab, token: TokenView<'_>, attr: Attr) -> u64 {
    let text = token.text;
    let flag = |b: bool| u64::from(b);
    match attr {
        Attr::Orth => string_id(text),
        Attr::Lower => string_id(&text.to_lowercase()),
        Attr::Norm => match token.norm {
            Some(norm) if !norm.is_empty() => string_id(norm),
            _ => string_id(&vocab.lex_norm(text)),
        },
        Attr::Shape => string_id(&word_shape(text)),
        Attr::Prefix => string_id(&prefix(text)),
        Attr::Suffix => string_id(&suffix(text)),
        Attr::Length => text.chars().count() as u64,
        Attr::Spacy => flag(token.spacy),
        Attr::IsAlpha => flag(!text.is_empty() && text.chars().all(py_isalpha)),
        Attr::IsAscii => flag(text.is_ascii()),
        Attr::IsDigit => flag(!text.is_empty() && text.chars().all(py_isdigit)),
        Attr::IsLower => flag(py_cased(text).0),
        Attr::IsPunct => flag(is_punct_text(text)),
        Attr::IsSpace => flag(!text.is_empty() && text.chars().all(py_isspace)),
        Attr::IsTitle => flag(py_cased(text).2),
        Attr::IsUpper => flag(py_cased(text).1),
    }
}
