//! `NLTKTextSplitter` over a port of NLTK's Punkt sentence tokenizer
//! (`nltk.tokenize.punkt`, NLTK 3.10.4).
//!
//! The Punkt models are not bundled: as `nltk.tokenize._get_punkt_tokenizer`
//! does, [`PunktTokenizer::new`] looks for `tokenizers/punkt_tab/<lang>/` in
//! the NLTK data path (`NLTK_DATA`, `~/nltk_data` and the system locations),
//! extracted or inside `punkt_tab.zip`, and fails with NLTK's "Resource
//! 'punkt_tab' not found" message when it is missing. Like NLTK, it never
//! downloads: install the data with `nltk.download('punkt_tab')`.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use langchain_core::{Error, Result};
use unicode_general_category::{GeneralCategory, get_general_category};

use crate::base::{SplitterConfig, TextSplitter};

const ORTHO_BEG_UC: i64 = 1 << 1;
const ORTHO_MID_UC: i64 = 1 << 2;
const ORTHO_UNK_UC: i64 = 1 << 3;
const ORTHO_BEG_LC: i64 = 1 << 4;
const ORTHO_MID_LC: i64 = 1 << 5;
const ORTHO_UNK_LC: i64 = 1 << 6;
const ORTHO_UC: i64 = ORTHO_BEG_UC + ORTHO_MID_UC + ORTHO_UNK_UC;
const ORTHO_LC: i64 = ORTHO_BEG_LC + ORTHO_MID_LC + ORTHO_UNK_LC;

/// `PunktParameters`: the model of one language.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PunktParameters {
    /// Known abbreviations (lower case, without the final period).
    pub abbrev_types: HashSet<String>,
    /// Known collocations whose first word ends in a period.
    pub collocations: HashSet<(String, String)>,
    /// Words that often start sentences.
    pub sent_starters: HashSet<String>,
    /// The orthographic contexts of each word type.
    pub ortho_context: HashMap<String, i64>,
}

/// Python's `str.isspace()`.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `\s` of the `regex` module NLTK matches with.
fn is_re_space(c: char) -> bool {
    c.is_whitespace()
}

/// `string.whitespace`.
fn is_ascii_py_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

/// `_re_non_word_chars` of the default `PunktLanguageVars`.
fn is_non_word(c: char) -> bool {
    matches!(
        c,
        ')' | '"'
            | ';'
            | '}'
            | ']'
            | '*'
            | ':'
            | '@'
            | '\''
            | '('
            | '{'
            | '['
            | '\u{2018}'
            | '\u{2019}'
            | '\u{201c}'
            | '\u{201d}'
            | '\u{ab}'
            | '\u{bb}'
            | '?'
            | '!'
    )
}

/// `_re_word_start`: characters that may start a word token.
fn is_word_start(c: char) -> bool {
    !matches!(c, '(' | '"' | '`' | '{' | '[' | ':' | ';' | '&' | '#' | '*' | '@' | ')' | '}' | ']')
        && !matches!(c, '-' | ',')
}

/// The characters `re_boundary_realignment` moves into the sentence.
fn is_closing(c: char) -> bool {
    matches!(
        c,
        '"' | '\''
            | ')'
            | ']'
            | '}'
            | '\u{2018}'
            | '\u{2019}'
            | '\u{201c}'
            | '\u{201d}'
            | '\u{ab}'
            | '\u{bb}'
    )
}

/// `\w` of the `regex` module (Unicode word characters).
fn is_word_char(c: char) -> bool {
    use GeneralCategory as G;
    c.is_alphanumeric()
        || matches!(
            get_general_category(c),
            G::NonspacingMark | G::SpacingMark | G::EnclosingMark | G::ConnectorPunctuation
        )
        || c == '\u{200c}'
        || c == '\u{200d}'
}

/// `\d`: decimal digits.
fn is_digit(c: char) -> bool {
    get_general_category(c) == GeneralCategory::DecimalNumber
}

/// The length in bytes of `_re_multi_char_punct`
/// (`\-{2,}|\.{2,}|(?:\.\s){2,}\.`) matched at the start of `s`.
fn multi_char_punct(s: &str) -> Option<usize> {
    let dashes = s.chars().take_while(|c| *c == '-').count();
    if dashes >= 2 {
        return Some(dashes);
    }
    let dots = s.chars().take_while(|c| *c == '.').count();
    if dots >= 2 {
        return Some(dots);
    }
    // (?:\.\s){2,}\. : as many ". " pairs as there are, then a period.
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut pairs = 0;
    while let (Some((_, '.')), Some((_, ws))) = (chars.get(2 * pairs), chars.get(2 * pairs + 1)) {
        if !is_re_space(*ws) {
            break;
        }
        pairs += 1;
    }
    let mut k = pairs;
    while k >= 2 {
        if let Some((at, '.')) = chars.get(2 * k) {
            return Some(at + 1);
        }
        k -= 1;
    }
    None
}

/// The end condition of a word token (the lookahead after `\S+?`).
fn ends_word(rest: &str) -> bool {
    let mut chars = rest.chars();
    match chars.next() {
        None => true,
        Some(c) if is_re_space(c) || is_non_word(c) => true,
        Some(_) if multi_char_punct(rest).is_some() => true,
        Some(',') => {
            let after = chars.as_str();
            match after.chars().next() {
                None => true,
                Some(c) => is_re_space(c) || is_non_word(c) || multi_char_punct(after).is_some(),
            }
        }
        Some(_) => false,
    }
}

/// `PunktLanguageVars.word_tokenize`: `findall` of `_word_tokenizer_re`.
pub fn word_tokenize(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pos = 0;
    while let Some(c) = s[pos..].chars().next() {
        if is_re_space(c) {
            pos += c.len_utf8();
            continue;
        }
        let rest = &s[pos..];
        let len = if let Some(n) = multi_char_punct(rest) {
            n
        } else if is_word_start(c) {
            let mut end = c.len_utf8();
            loop {
                if ends_word(&rest[end..]) {
                    break end;
                }
                match rest[end..].chars().next() {
                    Some(next) if !is_re_space(next) => end += next.len_utf8(),
                    _ => break end,
                }
            }
        } else {
            c.len_utf8()
        };
        out.push(&rest[..len]);
        pos += len;
    }
    out
}

/// `PunktToken`: a word with its annotations.
#[derive(Debug, Clone)]
struct PunktToken<'a> {
    tok: &'a str,
    typ: String,
    period_final: bool,
    sentbreak: bool,
    abbr: bool,
    ellipsis: bool,
}

impl<'a> PunktToken<'a> {
    fn new(tok: &'a str) -> Self {
        let lower = tok.to_lowercase();
        let typ = if is_numeric_token(&lower) { "##number##".to_owned() } else { lower };
        Self {
            tok,
            typ,
            period_final: tok.ends_with('.'),
            sentbreak: false,
            abbr: false,
            ellipsis: false,
        }
    }

    fn type_no_period(&self) -> &str {
        if self.typ.chars().count() > 1 && self.typ.ends_with('.') {
            &self.typ[..self.typ.len() - 1]
        } else {
            &self.typ
        }
    }

    fn type_no_sentperiod(&self) -> &str {
        if self.sentbreak { self.type_no_period() } else { &self.typ }
    }

    fn first_upper(&self) -> bool {
        self.tok.chars().next().is_some_and(char::is_uppercase)
    }

    fn first_lower(&self) -> bool {
        self.tok.chars().next().is_some_and(char::is_lowercase)
    }

    /// `_RE_ELLIPSIS`: `\.\.+$`.
    fn is_ellipsis(&self) -> bool {
        self.tok.len() >= 2 && self.tok.chars().all(|c| c == '.')
    }

    /// `_RE_INITIAL`: `[^\W\d]\.$`.
    fn is_initial(&self) -> bool {
        let mut chars = self.tok.chars();
        matches!((chars.next(), chars.next(), chars.next()), (Some(c), Some('.'), None)
            if is_word_char(c) && !is_digit(c))
    }
}

/// `_RE_NUMERIC`: `^-?[\.,]?\d[\d,\.-]*\.?$`.
fn is_numeric_token(s: &str) -> bool {
    let mut rest = s.strip_prefix('-').unwrap_or(s);
    rest = rest.strip_prefix(['.', ',']).unwrap_or(rest);
    let mut chars = rest.chars();
    if !chars.next().is_some_and(is_digit) {
        return false;
    }
    chars.all(|c| is_digit(c) || matches!(c, ',' | '.' | '-'))
}

const PUNCTUATION: &[&str] = &[";", ":", ",", ".", "!", "?"];

/// The orthographic heuristic's verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Starter {
    Yes,
    No,
    Unknown,
}

/// `PunktSentenceTokenizer` with the default `PunktLanguageVars`.
#[derive(Debug, Clone, Default)]
pub struct PunktSentenceTokenizer {
    params: PunktParameters,
}

impl PunktSentenceTokenizer {
    /// A tokenizer of the given parameters.
    pub fn new(params: PunktParameters) -> Self {
        Self { params }
    }

    /// The parameters.
    pub fn params(&self) -> &PunktParameters {
        &self.params
    }

    /// `_tokenize_words` and both annotation passes.
    fn annotated_tokens<'a>(&self, text: &'a str) -> Vec<PunktToken<'a>> {
        let mut tokens = Vec::new();
        for line in text.split('\n') {
            if line.chars().all(is_py_space) {
                continue;
            }
            tokens.extend(word_tokenize(line).into_iter().map(PunktToken::new));
        }
        for tok in &mut tokens {
            self.first_pass_annotation(tok);
        }
        for i in 0..tokens.len() {
            if i + 1 < tokens.len() {
                let (head, tail) = tokens.split_at_mut(i + 1);
                self.second_pass_annotation(&mut head[i], &tail[0]);
            }
        }
        tokens
    }

    fn first_pass_annotation(&self, tok: &mut PunktToken<'_>) {
        let text = tok.tok;
        if matches!(text, "." | "?" | "!") {
            tok.sentbreak = true;
        } else if tok.is_ellipsis() {
            tok.ellipsis = true;
        } else if tok.period_final && !text.ends_with("..") {
            let stem = text[..text.len() - 1].to_lowercase();
            let last = stem.rsplit('-').next().unwrap_or_default();
            if self.params.abbrev_types.contains(&stem) || self.params.abbrev_types.contains(last) {
                tok.abbr = true;
            } else {
                tok.sentbreak = true;
            }
        }
    }

    fn second_pass_annotation(&self, tok1: &mut PunktToken<'_>, tok2: &PunktToken<'_>) {
        if !tok1.period_final {
            return;
        }
        let typ = tok1.type_no_period().to_owned();
        let next_typ = tok2.type_no_sentperiod();
        let tok_is_initial = tok1.is_initial();
        if self.params.collocations.contains(&(typ.clone(), next_typ.to_owned())) {
            tok1.sentbreak = false;
            tok1.abbr = true;
            return;
        }
        if (tok1.abbr || tok1.ellipsis) && !tok_is_initial {
            if self.ortho_heuristic(tok2) == Starter::Yes {
                tok1.sentbreak = true;
                return;
            }
            if tok2.first_upper() && self.params.sent_starters.contains(next_typ) {
                tok1.sentbreak = true;
                return;
            }
        }
        if tok_is_initial || typ == "##number##" {
            let is_sent_starter = self.ortho_heuristic(tok2);
            if is_sent_starter == Starter::No {
                tok1.sentbreak = false;
                tok1.abbr = true;
                return;
            }
            if is_sent_starter == Starter::Unknown
                && tok_is_initial
                && tok2.first_upper()
                && self.ortho(next_typ) & ORTHO_LC == 0
            {
                tok1.sentbreak = false;
                tok1.abbr = true;
            }
        }
    }

    fn ortho(&self, typ: &str) -> i64 {
        self.params.ortho_context.get(typ).copied().unwrap_or(0)
    }

    fn ortho_heuristic(&self, tok: &PunktToken<'_>) -> Starter {
        if PUNCTUATION.contains(&tok.tok) {
            return Starter::No;
        }
        let ortho_context = self.ortho(tok.type_no_sentperiod());
        if tok.first_upper() && ortho_context & ORTHO_LC != 0 && ortho_context & ORTHO_MID_UC == 0 {
            return Starter::Yes;
        }
        if tok.first_lower() && (ortho_context & ORTHO_UC != 0 || ortho_context & ORTHO_BEG_LC == 0)
        {
            return Starter::No;
        }
        Starter::Unknown
    }

    /// `text_contains_sentbreak`: a sentence break before the last token.
    fn text_contains_sentbreak(&self, text: &str) -> bool {
        let tokens = self.annotated_tokens(text);
        tokens.iter().take(tokens.len().saturating_sub(1)).any(|t| t.sentbreak)
    }

    /// `_match_potential_end_contexts`: each potential sentence end as
    /// (its start, its end, where the next token starts) and its context.
    fn potential_end_contexts(&self, text: &str) -> Vec<(EndMatch, String)> {
        let mut out = Vec::new();
        let mut previous_slice = (0usize, 0usize);
        let mut previous_match: Option<EndMatch> = None;
        for m in period_contexts(text) {
            let before_text = &text[previous_slice.1..m.start];
            let mut index_after_last_space = last_whitespace_index(before_text);
            if index_after_last_space != 0 {
                index_after_last_space += previous_slice.1 + 1;
            } else {
                index_after_last_space = previous_slice.0;
            }
            let prev_word_slice = (index_after_last_space, m.start);
            if let Some(prev) = &previous_match
                && previous_slice.1 <= prev_word_slice.0
            {
                out.push((prev.clone(), prev.context(text, previous_slice)));
            }
            previous_match = Some(m);
            previous_slice = prev_word_slice;
        }
        if let Some(prev) = previous_match {
            let context = prev.context(text, previous_slice);
            out.push((prev, context));
        }
        out
    }

    /// `_slices_from_text`, as byte ranges.
    fn slices_from_text(&self, text: &str) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut last_break = 0;
        for (m, context) in self.potential_end_contexts(text) {
            if self.text_contains_sentbreak(&context) {
                out.push((last_break, m.end));
                last_break = m.next_tok.unwrap_or(m.end);
            }
        }
        out.push((last_break, text.trim_end_matches(is_py_space).len()));
        out
    }

    /// `_realign_boundaries`.
    fn realign_boundaries(text: &str, slices: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut realign = 0;
        for (i, &(start, stop)) in slices.iter().enumerate() {
            let sentence1 = (start + realign, stop);
            let nonempty = sentence1.0 < sentence1.1;
            let Some(&(start2, _)) = slices.get(i + 1) else {
                if nonempty {
                    out.push(sentence1);
                }
                continue;
            };
            let sentence2_end = slices[i + 1].1;
            let sentence2 = text.get(start2..sentence2_end.max(start2)).unwrap_or_default();
            if let Some((kept, end)) = boundary_realignment(sentence2) {
                out.push((sentence1.0, start2 + kept));
                realign = end;
            } else {
                realign = 0;
                if nonempty {
                    out.push(sentence1);
                }
            }
        }
        out
    }

    fn byte_spans(&self, text: &str, realign_boundaries: bool) -> Vec<(usize, usize)> {
        let slices = self.slices_from_text(text);
        if realign_boundaries { Self::realign_boundaries(text, &slices) } else { slices }
    }

    /// `span_tokenize`: the (start, end) character offsets of the
    /// sentences.
    pub fn span_tokenize(&self, text: &str, realign_boundaries: bool) -> Vec<(usize, usize)> {
        let to_chars = |byte: usize| text.get(..byte).map_or(0, |s| s.chars().count());
        self.byte_spans(text, realign_boundaries)
            .into_iter()
            .map(|(s, e)| (to_chars(s), to_chars(e)))
            .collect()
    }

    /// `tokenize`: the sentences of `text`.
    pub fn tokenize(&self, text: &str, realign_boundaries: bool) -> Vec<String> {
        self.byte_spans(text, realign_boundaries)
            .into_iter()
            .map(|(s, e)| text.get(s..e.max(s)).unwrap_or_default().to_owned())
            .collect()
    }
}

/// A match of `period_context_re`.
#[derive(Debug, Clone)]
struct EndMatch {
    start: usize,
    end: usize,
    after_tok_end: usize,
    next_tok: Option<usize>,
}

impl EndMatch {
    /// `text[previous_slice] + match.group() + match.group("after_tok")`.
    fn context(&self, text: &str, slice: (usize, usize)) -> String {
        let word = text.get(slice.0..slice.1.max(slice.0)).unwrap_or_default();
        format!("{word}{}{}", &text[self.start..self.end], &text[self.end..self.after_tok_end])
    }
}

/// `finditer` of `period_context_re`:
/// `[\.\?!](?=(?P<after_tok>NonWord|\s+(?P<next_tok>\S+)))`.
fn period_contexts(text: &str) -> Vec<EndMatch> {
    let mut out = Vec::new();
    for (start, c) in text.char_indices() {
        if !matches!(c, '.' | '?' | '!') {
            continue;
        }
        let end = start + 1;
        let rest = &text[end..];
        match rest.chars().next() {
            Some(n) if is_non_word(n) => {
                out.push(EndMatch { start, end, after_tok_end: end + n.len_utf8(), next_tok: None })
            }
            Some(n) if is_re_space(n) => {
                let ws: usize =
                    rest.chars().take_while(|c| is_re_space(*c)).map(char::len_utf8).sum();
                let word: usize =
                    rest[ws..].chars().take_while(|c| !is_re_space(*c)).map(char::len_utf8).sum();
                if word > 0 {
                    out.push(EndMatch {
                        start,
                        end,
                        after_tok_end: end + ws + word,
                        next_tok: Some(end + ws),
                    });
                }
            }
            _ => {}
        }
    }
    out
}

/// `_get_last_whitespace_index`: the last `string.whitespace` character,
/// or 0.
fn last_whitespace_index(text: &str) -> usize {
    text.char_indices().rev().find(|(_, c)| is_ascii_py_space(*c)).map_or(0, |(i, _)| i)
}

/// `re_boundary_realignment.match(text)`:
/// `["')\]}‘’“”«»]+?(?:\s+|(?=--)|$)` (multi-line): the length of the
/// closing characters kept and the end of the match.
fn boundary_realignment(text: &str) -> Option<(usize, usize)> {
    let mut kept = 0;
    for c in text.chars() {
        if !is_closing(c) {
            return None;
        }
        kept += c.len_utf8();
        let rest = &text[kept..];
        match rest.chars().next() {
            Some(n) if is_re_space(n) => {
                let ws: usize =
                    rest.chars().take_while(|c| is_re_space(*c)).map(char::len_utf8).sum();
                return Some((kept, kept + ws));
            }
            None => return Some((kept, kept)),
            Some(_) if rest.starts_with("--") => return Some((kept, kept)),
            Some(_) => {}
        }
    }
    None
}

/// Where a Punkt model was found.
#[derive(Debug, Clone)]
enum ModelDir {
    /// An extracted directory.
    Dir(PathBuf),
    /// A directory inside a zip file.
    Zip(PathBuf, String),
}

impl ModelDir {
    fn display(&self) -> String {
        match self {
            Self::Dir(p) => p.display().to_string(),
            Self::Zip(p, entry) => format!("{}/{entry}", p.display()),
        }
    }

    /// `_open_model_file`: the text of one model file.
    fn read(&self, file_name: &str) -> Result<String> {
        let missing = || {
            Error::InvalidInput(format!(
                "LookupError: The Punkt model in {} has no {}; reinstall it with \
                 nltk.download('punkt_tab')",
                py_repr(&self.display()),
                py_repr(file_name)
            ))
        };
        let bytes = match self {
            Self::Dir(dir) => std::fs::read(dir.join(file_name)).map_err(|_| missing())?,
            Self::Zip(zip_path, entry) => {
                let file = std::fs::File::open(zip_path).map_err(|_| missing())?;
                let mut archive = zip::ZipArchive::new(file).map_err(|_| missing())?;
                let mut member =
                    archive.by_name(&format!("{entry}{file_name}")).map_err(|_| missing())?;
                let mut bytes = Vec::new();
                member
                    .read_to_end(&mut bytes)
                    .map_err(|e| Error::InvalidInput(format!("{file_name}: {e}")))?;
                bytes
            }
        };
        String::from_utf8(bytes).map_err(|e| {
            Error::InvalidInput(format!("UnicodeDecodeError: 'utf-8' codec in {file_name}: {e}"))
        })
    }
}

/// `repr()` of a str, for the paths of NLTK's messages.
fn py_repr(s: &str) -> String {
    if s.contains('\'') && !s.contains('"') {
        format!("\"{}\"", s.replace('\\', "\\\\"))
    } else {
        format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}

/// The lines of a text file read in universal-newline mode, each without
/// its `\n` (`TabDecoder.rm_nl`).
fn text_lines(content: &str) -> Vec<String> {
    let content = content.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<String> = content.split('\n').map(str::to_owned).collect();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// Python's `int()` of a str.
fn py_int(text: &str) -> Option<i64> {
    let t = text.trim_matches(is_py_space);
    let (negative, digits) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
    {
        return None;
    }
    let mut value: i64 = 0;
    for c in digits.chars().filter(|c| *c != '_') {
        let d = c.to_digit(10).or_else(|| {
            // Other Unicode decimal digits count as their value.
            if is_digit(c) {
                let mut base = c;
                while let Some(prev) = char::from_u32(u32::from(base).wrapping_sub(1)) {
                    if !is_digit(prev) {
                        break;
                    }
                    base = prev;
                }
                Some(u32::from(c) - u32::from(base))
            } else {
                None
            }
        })?;
        value = value.checked_mul(10)?.checked_add(i64::from(d))?;
    }
    Some(if negative { -value } else { value })
}

/// `load_punkt_params`: the four files of a `punkt_tab` model.
fn load_punkt_params(dir: &ModelDir) -> Result<PunktParameters> {
    let tups = |content: &str| -> Vec<Vec<String>> {
        text_lines(content).iter().map(|l| l.split('\t').map(str::to_owned).collect()).collect()
    };
    let mut params = PunktParameters::default();
    for row in tups(&dir.read("collocations.tab")?) {
        if let [a, b] = row.as_slice() {
            params.collocations.insert((a.clone(), b.clone()));
        }
    }
    params.sent_starters = text_lines(&dir.read("sent_starters.txt")?).into_iter().collect();
    params.abbrev_types = text_lines(&dir.read("abbrev_types.txt")?).into_iter().collect();
    for row in tups(&dir.read("ortho_context.tab")?) {
        let [a, b] = row.as_slice() else {
            return Err(Error::InvalidInput(format!(
                "ValueError: not enough values to unpack (expected 2, got {}) in ortho_context.tab",
                row.len()
            )));
        };
        let value = py_int(b).ok_or_else(|| {
            Error::InvalidInput(format!(
                "ValueError: invalid literal for int() with base 10: {}",
                py_repr(b)
            ))
        })?;
        params.ortho_context.insert(a.clone(), value);
    }
    Ok(params)
}

/// `os.path.expanduser`.
fn expanduser(path: &str) -> Option<PathBuf> {
    let Some(rest) = path.strip_prefix('~') else {
        return Some(PathBuf::from(path));
    };
    if !(rest.is_empty() || rest.starts_with('/') || (cfg!(windows) && rest.starts_with('\\'))) {
        return Some(PathBuf::from(path));
    }
    let home = if cfg!(windows) {
        std::env::var_os("USERPROFILE").or_else(|| {
            let drive = std::env::var_os("HOMEDRIVE")?;
            let mut p = drive;
            p.push(std::env::var_os("HOMEPATH")?);
            Some(p)
        })
    } else {
        std::env::var_os("HOME")
    }?;
    let rest = rest.trim_start_matches(['/', '\\']);
    let mut out = PathBuf::from(home);
    if !rest.is_empty() {
        out.push(rest);
    }
    Some(out)
}

/// `nltk.data.path`: `NLTK_DATA`, `~/nltk_data` and the common locations.
///
/// The `sys.prefix` locations of the Python interpreter have no
/// counterpart here and are left out.
pub fn nltk_data_path() -> Vec<PathBuf> {
    let mut path = Vec::new();
    if let Some(env) = std::env::var_os("NLTK_DATA") {
        for d in std::env::split_paths(&env) {
            let d = d.to_string_lossy().into_owned();
            if !d.is_empty() {
                path.extend(expanduser(&d));
            }
        }
    }
    if std::env::var_os("APPENGINE_RUNTIME").is_none()
        && let Some(home) = expanduser("~/nltk_data")
    {
        path.push(home);
    }
    if cfg!(windows) {
        let appdata = std::env::var("APPDATA").unwrap_or_else(|_| "C:\\".to_owned());
        path.push(Path::new(&appdata).join("nltk_data"));
        path.extend(["C:\\nltk_data", "D:\\nltk_data", "E:\\nltk_data"].map(PathBuf::from));
    } else {
        path.extend(
            [
                "/usr/share/nltk_data",
                "/usr/local/share/nltk_data",
                "/usr/lib/nltk_data",
                "/usr/local/lib/nltk_data",
            ]
            .map(PathBuf::from),
        );
    }
    path
}

/// Whether the zip file has the directory `entry` (an entry of that name,
/// or one below it).
fn zip_has_dir(zip_path: &Path, entry: &str) -> bool {
    let Ok(file) = std::fs::File::open(zip_path) else { return false };
    let Ok(archive) = zip::ZipArchive::new(file) else { return false };
    archive.file_names().filter_map(std::result::Result::ok).any(|n| n.starts_with(entry))
}

/// `nltk.data.find(resource_name)` for a directory resource.
fn find(resource_name: &str, paths: &[PathBuf]) -> Result<ModelDir> {
    let zip_split = resource_name.find(".zip").map(|i| {
        let (zip, rest) = resource_name.split_at(i + 4);
        (zip.to_owned(), rest.trim_start_matches('/').to_owned())
    });
    for root in paths {
        let is_zip_file = root.is_file() && root.to_string_lossy().ends_with(".zip");
        if is_zip_file {
            if zip_has_dir(root, resource_name) {
                return Ok(ModelDir::Zip(root.clone(), resource_name.to_owned()));
            }
        } else if root.as_os_str().is_empty() || root.is_dir() {
            match &zip_split {
                None => {
                    let p = root.join(resource_name);
                    if p.exists() {
                        return Ok(ModelDir::Dir(p));
                    }
                }
                Some((zipfile, entry)) => {
                    let p = root.join(zipfile);
                    if p.exists() && zip_has_dir(&p, entry) {
                        return Ok(ModelDir::Zip(p, entry.clone()));
                    }
                }
            }
        }
    }
    if zip_split.is_none() {
        let pieces: Vec<&str> = resource_name.split('/').collect();
        for i in 0..pieces.len().min(8) {
            let mut modified: Vec<String> = pieces[..i].iter().map(|s| (*s).to_owned()).collect();
            modified.push(format!("{}.zip", pieces[i]));
            modified.extend(pieces[i..].iter().map(|s| (*s).to_owned()));
            if let Ok(found) = find(&modified.join("/"), paths) {
                return Ok(found);
            }
        }
    }
    let parts: Vec<&str> = resource_name.split('/').collect();
    let mut zipname = parts.get(1).copied().unwrap_or(parts[0]).to_owned();
    if let Some(stem) = zipname.strip_suffix(".zip") {
        zipname = stem.to_owned();
    }
    let msg = format!(
        "Resource '{zipname}' not found.\nPlease use the NLTK Downloader to obtain the \
         resource:\n\n>>> import nltk\n>>> nltk.download('{zipname}')\n"
    );
    let mut msg: String = msg
        .split_inclusive('\n')
        .map(|l| if l.trim().is_empty() { l.to_owned() } else { format!("  {l}") })
        .collect();
    msg.push_str("\n  For more information see: https://www.nltk.org/data.html\n");
    msg.push_str(&format!("\n  Attempted to load '{resource_name}'\n"));
    msg.push_str("\n  Searched in:");
    for p in paths {
        msg.push_str(&format!("\n    - {}", py_repr(&p.to_string_lossy())));
    }
    let sep = "*".repeat(70);
    Err(Error::InvalidInput(format!("LookupError: \n{sep}\n{msg}\n{sep}\n")))
}

/// `_punkt_language`: a model name that names one `punkt_tab` directory.
fn punkt_language(lang: &str) -> Result<&str> {
    use GeneralCategory as G;
    let alnum = |c: char| {
        matches!(
            get_general_category(c),
            G::UppercaseLetter
                | G::LowercaseLetter
                | G::TitlecaseLetter
                | G::ModifierLetter
                | G::OtherLetter
                | G::DecimalNumber
                | G::LetterNumber
                | G::OtherNumber
        )
    };
    const DEVICES: &[&str] = &["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"];
    let upper = lang.trim().to_uppercase();
    let device = cfg!(windows)
        && (DEVICES.contains(&upper.as_str())
            || ["COM", "LPT"].iter().any(|p| {
                upper.strip_prefix(p).is_some_and(|n| {
                    n.chars().count() == 1
                        && n.chars()
                            .all(|c| matches!(c, '1'..='9' | '\u{b9}' | '\u{b2}' | '\u{b3}'))
                })
            }));
    if lang.is_empty() || !lang.chars().all(|c| alnum(c) || c == '-' || c == '_') || device {
        return Err(Error::InvalidInput(format!(
            "ValueError: Invalid Punkt language name: {}",
            py_repr(lang)
        )));
    }
    Ok(lang)
}

/// `PunktTokenizer`: the Punkt tokenizer of an installed `punkt_tab` model.
#[derive(Debug, Clone)]
pub struct PunktTokenizer {
    tokenizer: PunktSentenceTokenizer,
    lang: String,
}

impl PunktTokenizer {
    /// `PunktTokenizer(lang)`: loads `tokenizers/punkt_tab/<lang>/` from
    /// [`nltk_data_path`].
    pub fn new(lang: &str) -> Result<Self> {
        Self::with_paths(lang, &nltk_data_path())
    }

    /// Like [`PunktTokenizer::new`], searching `paths` (`find(..., paths)`).
    pub fn with_paths(lang: &str, paths: &[PathBuf]) -> Result<Self> {
        let lang = punkt_language(lang)?;
        let dir = find(&format!("tokenizers/punkt_tab/{lang}/"), paths)?;
        let params = load_punkt_params(&dir)?;
        Ok(Self { tokenizer: PunktSentenceTokenizer::new(params), lang: lang.to_owned() })
    }

    /// The language of the model.
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// The sentence tokenizer.
    pub fn tokenizer(&self) -> &PunktSentenceTokenizer {
        &self.tokenizer
    }
}

impl std::ops::Deref for PunktTokenizer {
    type Target = PunktSentenceTokenizer;

    fn deref(&self) -> &PunktSentenceTokenizer {
        &self.tokenizer
    }
}

/// `nltk.sent_tokenize(text, language)`.
pub fn sent_tokenize(text: &str, language: &str) -> Result<Vec<String>> {
    Ok(PunktTokenizer::new(language)?.tokenize(text, true))
}

/// `NLTKTextSplitter`: sentences of NLTK's Punkt tokenizer, merged into
/// chunks.
#[derive(Debug, Clone)]
pub struct NLTKTextSplitter {
    config: SplitterConfig,
    separator: String,
    use_span_tokenize: bool,
    tokenizer: PunktSentenceTokenizer,
}

impl NLTKTextSplitter {
    /// `NLTKTextSplitter(separator, language, use_span_tokenize=...)`:
    /// loads the `punkt_tab` model of `language` (`"english"` in Python).
    /// The separator must be empty with `use_span_tokenize`.
    pub fn new(
        config: SplitterConfig,
        separator: impl Into<String>,
        language: &str,
        use_span_tokenize: bool,
    ) -> Result<Self> {
        let separator = separator.into();
        if use_span_tokenize && !separator.is_empty() {
            return Err(Error::InvalidInput(
                "When use_span_tokenize is True, separator should be ''".into(),
            ));
        }
        let tokenizer = PunktTokenizer::new(language)?.tokenizer;
        Ok(Self { config, separator, use_span_tokenize, tokenizer })
    }

    /// Like [`NLTKTextSplitter::new`] with an already loaded tokenizer.
    pub fn with_tokenizer(
        config: SplitterConfig,
        separator: impl Into<String>,
        tokenizer: PunktSentenceTokenizer,
        use_span_tokenize: bool,
    ) -> Result<Self> {
        let separator = separator.into();
        if use_span_tokenize && !separator.is_empty() {
            return Err(Error::InvalidInput(
                "When use_span_tokenize is True, separator should be ''".into(),
            ));
        }
        Ok(Self { config, separator, use_span_tokenize, tokenizer })
    }

    /// `_span_tokenize`: each sentence with the text before it since the
    /// previous sentence.
    fn span_splits(&self, text: &str) -> Vec<String> {
        let spans = self.tokenizer.byte_spans(text, true);
        let mut splits = Vec::with_capacity(spans.len());
        for (i, &(start, end)) in spans.iter().enumerate() {
            let from = if i > 0 { spans[i - 1].1 } else { start };
            // `text[prev_end:start] + text[start:end]`
            let gap = text.get(from..start.max(from)).unwrap_or_default();
            let sentence = text.get(start..end.max(start)).unwrap_or_default();
            splits.push(format!("{gap}{sentence}"));
        }
        splits
    }
}

impl TextSplitter for NLTKTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let splits = if self.use_span_tokenize {
            self.span_splits(text)
        } else {
            self.tokenizer.tokenize(text, true)
        };
        self.config.merge_splits(&splits, &self.separator)
    }

    fn config(&self) -> &SplitterConfig {
        &self.config
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn english() -> PunktSentenceTokenizer {
        let mut params = PunktParameters::default();
        params.abbrev_types.extend(["dr", "mr", "u.s", "e.g"].map(String::from));
        params.sent_starters.extend(["the", "but"].map(String::from));
        params.ortho_context.insert("smith".into(), ORTHO_BEG_UC | ORTHO_MID_UC);
        PunktSentenceTokenizer::new(params)
    }

    #[test]
    fn word_tokenize_as_punkt() {
        assert_eq!(
            word_tokenize("Hello, world... (it's) e.g. fine--yes"),
            ["Hello", ",", "world", "...", "(", "it", "'s", ")", "e.g.", "fine", "--", "yes"]
        );
        assert_eq!(word_tokenize("a . . . b"), ["a", ". . .", "b"]);
        assert_eq!(word_tokenize("x,y,"), ["x,y", ","]);
    }

    #[test]
    fn sentences_as_punkt() {
        let t = english();
        assert_eq!(
            t.tokenize("Mr. Smith went home. He slept.", true),
            ["Mr. Smith went home.", "He slept."]
        );
        assert_eq!(t.tokenize("(Sent one.) Sent two.", true), ["(Sent one.)", "Sent two."]);
        assert_eq!(
            t.tokenize("Very bad acting!!! I promise.", true),
            ["Very bad acting!!!", "I promise."]
        );
        assert_eq!(t.span_tokenize("Ça va. Très bien.  ", true), [(0, 6), (7, 17)]);
        assert_eq!(t.tokenize("It costs 5. Then more.", true), ["It costs 5.", "Then more."]);
        assert!(t.tokenize("   ", true).is_empty());
    }

    #[test]
    fn python_int() {
        assert_eq!(py_int(" 5"), Some(5));
        assert_eq!(py_int("1_0"), Some(10));
        assert_eq!(py_int("+5"), Some(5));
        assert_eq!(py_int("\u{0665}"), Some(5));
        assert_eq!(py_int("_1"), None);
        assert_eq!(py_int("1__0"), None);
    }

    fn write_model(root: &Path) {
        let dir = root.join("tokenizers/punkt_tab/english");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("collocations.tab"), "").unwrap();
        std::fs::write(dir.join("sent_starters.txt"), "the\r\nbut\n").unwrap();
        std::fs::write(dir.join("abbrev_types.txt"), "dr\nmr\n").unwrap();
        std::fs::write(dir.join("ortho_context.tab"), "smith\t 6\n").unwrap();
    }

    #[test]
    fn loads_punkt_tab_and_splits() {
        let root = std::env::temp_dir().join(format!("nltk-test-{}", std::process::id()));
        write_model(&root);
        let tokenizer = PunktTokenizer::with_paths("english", std::slice::from_ref(&root)).unwrap();
        assert_eq!(tokenizer.params().ortho_context["smith"], 6);
        assert!(tokenizer.params().sent_starters.contains("the"));
        let missing =
            PunktTokenizer::with_paths("german", std::slice::from_ref(&root)).unwrap_err();
        assert!(missing.to_string().contains("Resource 'punkt_tab' not found."));
        assert!(
            PunktTokenizer::with_paths("../x", &[]).unwrap_err().to_string().contains("Invalid")
        );

        let config = SplitterConfig::new(30, 0).unwrap();
        let splitter = NLTKTextSplitter::with_tokenizer(
            config.clone(),
            "\n\n",
            tokenizer.tokenizer().clone(),
            false,
        )
        .unwrap();
        assert_eq!(
            splitter.split_text("Dr. Who came. He left. Then I slept.").unwrap(),
            ["Dr. Who came.\n\nHe left.", "Then I slept."]
        );
        let spans = NLTKTextSplitter::with_tokenizer(
            config.clone(),
            "",
            tokenizer.tokenizer().clone(),
            true,
        )
        .unwrap();
        assert_eq!(spans.split_text("One here.  Two there.").unwrap(), ["One here.  Two there."]);
        assert!(
            NLTKTextSplitter::with_tokenizer(config, "x", PunktSentenceTokenizer::default(), true)
                .is_err()
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn finds_models_in_zip_files() {
        use std::io::Write;
        let root = std::env::temp_dir().join(format!("nltk-zip-test-{}", std::process::id()));
        std::fs::create_dir_all(root.join("tokenizers")).unwrap();
        let file = std::fs::File::create(root.join("tokenizers/punkt_tab.zip")).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default();
        for (name, body) in [
            ("collocations.tab", "s.\tbach\n"),
            ("sent_starters.txt", ""),
            ("abbrev_types.txt", "etc\n"),
            ("ortho_context.tab", ""),
        ] {
            zip.start_file(format!("punkt_tab/english/{name}"), options).unwrap();
            zip.write_all(body.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
        let tokenizer = PunktTokenizer::with_paths("english", std::slice::from_ref(&root)).unwrap();
        assert!(tokenizer.params().collocations.contains(&("s.".into(), "bach".into())));
        assert!(tokenizer.params().abbrev_types.contains("etc"));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
