//! `SpacyTextSplitter` over a port of spaCy's blank English pipeline with
//! the rule-based `sentencizer` (spaCy 3.8.21): the English tokenizer
//! (`spacy/tokenizer.pyx` with the English prefixes, suffixes, infixes,
//! tokenizer exceptions and `URL_MATCH`) and `Sentencizer.predict`.
//!
//! Trained pipelines such as the default `en_core_web_sm` cannot run here:
//! loading one fails with spaCy's `E050` error, as `spacy.load` does when
//! the model package is not installed.

mod char_classes;
mod exceptions;
mod tokenizer;

use langchain_core::{Error, Result};
use unicode_general_category::get_general_category;

use crate::base::{SplitterConfig, TextSplitter};
use tokenizer::{Token, Tokenizer};

/// `Language.max_length`'s default (`10**6`).
pub const SPACY_DEFAULT_MAX_LENGTH: usize = 1_000_000;

/// `Sentencizer.default_punct_chars`.
pub const SENTENCIZER_DEFAULT_PUNCT_CHARS: &[&str] = &[
    "!", ".", "?", "։", "؟", "۔", "܀", "܁", "܂", "߹", "।", "॥", "၊", "။", "።", "፧", "፨", "᙮", "᜵",
    "᜶", "᠃", "᠉", "᥄", "᥅", "᪨", "᪩", "᪪", "᪫", "᭚", "᭛", "᭞", "᭟", "᰻", "᰼", "᱾", "᱿", "‼", "‽",
    "⁇", "⁈", "⁉", "⸮", "⸼", "꓿", "꘎", "꘏", "꛳", "꛷", "꡶", "꡷", "꣎", "꣏", "꤯", "꧈", "꧉", "꩝", "꩞",
    "꩟", "꫰", "꫱", "꯫", "﹒", "﹖", "﹗", "！", "．", "？", "𐩖", "𐩗", "𑁇", "𑁈", "𑂾", "𑂿", "𑃀", "𑃁",
    "𑅁", "𑅂", "𑅃", "𑇅", "𑇆", "𑇍", "𑇞", "𑇟", "𑈸", "𑈹", "𑈻", "𑈼", "𑊩", "𑑋", "𑑌", "𑗂", "𑗃", "𑗉", "𑗊",
    "𑗋", "𑗌", "𑗍", "𑗎", "𑗏", "𑗐", "𑗑", "𑗒", "𑗓", "𑗔", "𑗕", "𑗖", "𑗗", "𑙁", "𑙂", "𑜼", "𑜽", "𑜾", "𑩂",
    "𑩃", "𑪛", "𑪜", "𑱁", "𑱂", "𖩮", "𖩯", "𖫵", "𖬷", "𖬸", "𖭄", "𛲟", "𝪈", "｡", "。",
];

/// `Errors.E088`, raised by `Language.make_doc` for texts longer than
/// `max_length` characters.
fn e088(length: usize, max_length: usize) -> Error {
    Error::InvalidInput(format!(
        "[E088] Text of length {length} exceeds maximum of {max_length}. The parser and NER \
         models require roughly 1GB of temporary memory per 100,000 characters in the input. \
         This means long texts may cause memory allocation errors. If you're not using the \
         parser or NER, it's probably safe to increase the `nlp.max_length` limit. The limit \
         is in number of characters, so you can check whether your inputs are too long by \
         checking `len(text)`."
    ))
}

/// `Errors.E030`: `Doc.sents` without sentence boundaries.
fn e030() -> Error {
    Error::InvalidInput(
        "[E030] Sentence boundaries unset. You can add the 'sentencizer' component to the \
         pipeline with: `nlp.add_pipe('sentencizer')`. Alternatively, add the dependency parser \
         or sentence recognizer, or set sentence boundaries by setting `doc[i].is_sent_start`."
            .into(),
    )
}

/// `spacy.errors.OLD_MODEL_SHORTCUTS`.
const OLD_MODEL_SHORTCUTS: &[(&str, &str)] = &[
    ("en", "en_core_web_sm"),
    ("de", "de_core_news_sm"),
    ("es", "es_core_news_sm"),
    ("pt", "pt_core_news_sm"),
    ("fr", "fr_core_news_sm"),
    ("it", "it_core_news_sm"),
    ("nl", "nl_core_news_sm"),
    ("el", "el_core_news_sm"),
    ("nb", "nb_core_news_sm"),
    ("lt", "lt_core_news_sm"),
    ("xx", "xx_ent_wiki_sm"),
];

/// The error `spacy.load(name)` raises when `name` is neither an installed
/// package nor a model directory (`E941` for the old shortcuts, else `E050`).
fn model_not_found(name: &str) -> Error {
    if let Some((_, full)) = OLD_MODEL_SHORTCUTS.iter().find(|(short, _)| *short == name) {
        return Error::Config(format!(
            "[E941] Can't find model '{name}'. It looks like you're trying to load a model from \
             a shortcut, which is obsolete as of spaCy v3.0. To load the model, use its full \
             name instead:\n\nnlp = spacy.load(\"{full}\")\n\nFor more details on the available \
             models, see the models directory: https://spacy.io/models and if you want to \
             create a blank model, use spacy.blank: nlp = spacy.blank(\"{name}\")"
        ));
    }
    Error::Config(format!(
        "[E050] Can't find model '{name}'. It doesn't seem to be a Python package or a valid \
         path to a data directory."
    ))
}

/// `lex_attrs.is_punct`: every character is in a Unicode `P*` category.
fn is_punct(text: &str) -> bool {
    use unicode_general_category::GeneralCategory as G;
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

/// A processed text: the tokens and, when the pipeline sets them, the
/// sentence starts (`Token.sent_start == 1`).
#[derive(Debug, Clone)]
pub struct SpacyDoc {
    tokens: Vec<Token>,
    sent_starts: Option<Vec<bool>>,
}

impl SpacyDoc {
    /// The token texts.
    pub fn tokens(&self) -> Vec<&str> {
        self.tokens.iter().map(|t| t.text.as_str()).collect()
    }

    /// `Doc.text`: the tokens with their trailing spaces.
    pub fn text(&self) -> String {
        self.span_text_with_ws(0, self.tokens.len())
    }

    fn span_text_with_ws(&self, start: usize, end: usize) -> String {
        let mut out = String::new();
        for t in &self.tokens[start..end] {
            out.push_str(&t.text);
            if t.spacy {
                out.push(' ');
            }
        }
        out
    }

    /// `[(s.text, s.text_with_ws) for s in doc.sents]`.
    ///
    /// # Errors
    /// `E030` when the pipeline sets no sentence boundaries and the text has
    /// more than one token.
    pub fn sents(&self) -> Result<Vec<(String, String)>> {
        let n = self.tokens.len();
        // `has_annotation("SENT_START")`: empty and one-token docs always
        // have it; otherwise some token after the first must be set.
        let starts = match &self.sent_starts {
            Some(starts) => starts.clone(),
            None if n <= 1 => vec![true; n],
            None => return Err(e030()),
        };
        let mut bounds = Vec::new();
        let mut start = 0;
        for (i, &is_start) in starts.iter().enumerate().skip(1) {
            if is_start {
                bounds.push((start, i));
                start = i;
            }
        }
        if start != n {
            bounds.push((start, n));
        }
        Ok(bounds
            .into_iter()
            .map(|(s, e)| {
                let with_ws = self.span_text_with_ws(s, e);
                let mut text = with_ws.clone();
                if e > s && self.tokens[e - 1].spacy {
                    text.pop();
                }
                (text, with_ws)
            })
            .collect())
    }
}

/// `English()`, optionally with the `sentencizer` pipe.
#[derive(Debug)]
pub struct SpacyPipeline {
    tokenizer: Tokenizer,
    sentencizer: Option<Vec<String>>,
    max_length: usize,
}

impl SpacyPipeline {
    /// `English()` + `add_pipe("sentencizer")` with the default punctuation.
    ///
    /// # Errors
    /// If a tokenizer expression fails to compile.
    pub fn english_sentencizer() -> Result<Self> {
        Ok(Self {
            tokenizer: Tokenizer::english()?,
            sentencizer: Some(
                SENTENCIZER_DEFAULT_PUNCT_CHARS.iter().map(|s| (*s).to_owned()).collect(),
            ),
            max_length: SPACY_DEFAULT_MAX_LENGTH,
        })
    }

    /// `spacy.load(name)` as `_make_spacy_pipeline_for_splitting` calls it:
    /// `blank:en` is a blank English pipeline (no sentence boundaries); any
    /// other name needs a model package, which cannot be loaded here, so it
    /// fails with spaCy's `E050` (or `E941` for the old shortcuts).
    ///
    /// # Errors
    /// For every name except `blank:en`.
    pub fn load(name: &str) -> Result<Self> {
        if name == "blank:en" {
            return Ok(Self {
                tokenizer: Tokenizer::english()?,
                sentencizer: None,
                max_length: SPACY_DEFAULT_MAX_LENGTH,
            });
        }
        Err(model_not_found(name))
    }

    /// Sets `nlp.max_length`.
    #[must_use]
    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }

    /// `nlp(text)`.
    ///
    /// # Errors
    /// `E088` for texts longer than `max_length` characters.
    pub fn call(&self, text: &str) -> Result<SpacyDoc> {
        let length = text.chars().count();
        if length > self.max_length {
            return Err(e088(length, self.max_length));
        }
        let tokens = self.tokenizer.tokenize(text)?;
        let sent_starts = self.sentencizer.as_ref().map(|punct| predict(&tokens, punct));
        Ok(SpacyDoc { tokens, sent_starts })
    }
}

/// `Sentencizer.predict` for one doc.
fn predict(tokens: &[Token], punct_chars: &[String]) -> Vec<bool> {
    let mut guesses = vec![false; tokens.len()];
    if tokens.is_empty() {
        return guesses;
    }
    let mut start = 0;
    let mut seen_period = false;
    guesses[0] = true;
    for (i, token) in tokens.iter().enumerate() {
        let is_in_punct_chars = punct_chars.contains(&token.text);
        if seen_period && !is_punct(&token.text) && !is_in_punct_chars {
            guesses[start] = true;
            start = i;
            seen_period = false;
        } else if is_in_punct_chars {
            seen_period = true;
        }
    }
    if start < tokens.len() {
        guesses[start] = true;
    }
    guesses
}

/// `SpacyTextSplitter`: sentences of a spaCy pipeline, merged into chunks.
#[derive(Debug)]
pub struct SpacyTextSplitter {
    config: SplitterConfig,
    separator: String,
    strip_whitespace: bool,
    pipeline: SpacyPipeline,
}

impl SpacyTextSplitter {
    /// `SpacyTextSplitter(separator, pipeline, max_length,
    /// strip_whitespace=...)`; Python's defaults are `"\n\n"`,
    /// `"en_core_web_sm"`, `1_000_000` and `True`.
    ///
    /// As in Python, `pipeline="sentencizer"` builds `English()` with the
    /// `sentencizer` pipe and keeps its default `max_length` (the argument
    /// only applies to loaded models); any other pipeline goes through
    /// [`SpacyPipeline::load`].
    ///
    /// # Errors
    /// When the pipeline cannot be loaded (spaCy's `E050`/`E941`).
    pub fn new(
        config: SplitterConfig,
        separator: impl Into<String>,
        pipeline: &str,
        max_length: usize,
        strip_whitespace: bool,
    ) -> Result<Self> {
        let pipeline = if pipeline == "sentencizer" {
            SpacyPipeline::english_sentencizer()?
        } else {
            SpacyPipeline::load(pipeline)?.with_max_length(max_length)
        };
        Ok(Self { config, separator: separator.into(), strip_whitespace, pipeline })
    }

    /// `SpacyTextSplitter(pipeline="sentencizer")` with Python's other
    /// defaults (`separator="\n\n"`, `strip_whitespace=True`).
    ///
    /// # Errors
    /// If a tokenizer expression fails to compile.
    pub fn sentencizer(config: SplitterConfig) -> Result<Self> {
        Self::new(config, "\n\n", "sentencizer", SPACY_DEFAULT_MAX_LENGTH, true)
    }

    /// The underlying pipeline.
    pub fn pipeline(&self) -> &SpacyPipeline {
        &self.pipeline
    }
}

impl TextSplitter for SpacyTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let splits: Vec<String> = self
            .pipeline
            .call(text)?
            .sents()?
            .into_iter()
            .map(|(text, with_ws)| if self.strip_whitespace { text } else { with_ws })
            .collect();
        self.config.merge_splits(&splits, &self.separator)
    }

    fn config(&self) -> &SplitterConfig {
        &self.config
    }
}
