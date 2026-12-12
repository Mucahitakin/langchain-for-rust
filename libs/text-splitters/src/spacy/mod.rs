//! `SpacyTextSplitter` over a port of spaCy's English pipelines (spaCy
//! 3.8.21).
//!
//! The blank pipeline has the English tokenizer (`spacy/tokenizer.pyx` with
//! the English prefixes, suffixes, infixes, tokenizer exceptions and
//! `URL_MATCH`) and, optionally, the rule-based `sentencizer`.
//!
//! With the `spacy-models` feature, trained pipelines such as the default
//! `en_core_web_sm` are loaded from an installed model package or a model
//! directory, and their `tok2vec`, `tagger`, `parser` and `senter` run in
//! Rust. Packages are searched in the folders of the
//! `LANGCHAIN_SPACY_MODELS` environment variable, on `PYTHONPATH`, in the
//! site-packages of the active virtual or conda environment and of the
//! `python` on `PATH`, in the user site-packages and in the per-user data
//! folder `langchain-rust/spacy-models`. Components that set neither tags
//! nor sentence boundaries (`ner`, `lemmatizer`, `attribute_ruler`, ...)
//! are not run.

mod char_classes;
mod exceptions;
mod tokenizer;

#[cfg(feature = "spacy-models")]
mod arch;
#[cfg(feature = "spacy-models")]
mod config;
#[cfg(feature = "spacy-models")]
mod hash;
#[cfg(feature = "spacy-install")]
mod install;
#[cfg(feature = "spacy-models")]
mod lexeme;
#[cfg(feature = "spacy-models")]
mod model;
#[cfg(feature = "spacy-models")]
mod msgpack;
#[cfg(feature = "spacy-models")]
mod parser;
#[cfg(feature = "spacy-models")]
mod symbols;
#[cfg(feature = "spacy-models")]
mod thinc;

#[cfg(feature = "spacy-install")]
pub use install::SpacyModelWheel;
#[cfg(feature = "spacy-models")]
pub use model::spacy_models_dir;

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

/// Whether `spacy.load` raises this error as an `OSError` (no such model,
/// or a model directory without its `meta.json` or `config.cfg`).
pub fn is_spacy_os_error(error: &Error) -> bool {
    let text = error.to_string();
    ["[E050]", "[E052]", "[E053]", "[E941]"].iter().any(|code| text.contains(code))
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
/// sentence starts (`Token.sent_start == 1`), tags and dependencies.
#[derive(Debug, Clone, Default)]
pub struct SpacyDoc {
    tokens: Vec<Token>,
    sent_starts: Option<Vec<bool>>,
    tags: Option<Vec<String>>,
    heads: Option<Vec<usize>>,
    deps: Option<Vec<String>>,
}

impl SpacyDoc {
    /// `[token.tag_ for token in doc]`, when the pipeline has a tagger.
    pub fn tags(&self) -> Option<Vec<&str>> {
        self.tags.as_ref().map(|tags| tags.iter().map(String::as_str).collect())
    }

    /// `[token.head.i for token in doc]`, when the pipeline has a parser.
    pub fn heads(&self) -> Option<&[usize]> {
        self.heads.as_deref()
    }

    /// `[token.dep_ for token in doc]`, when the pipeline has a parser.
    pub fn deps(&self) -> Option<Vec<&str>> {
        self.deps.as_ref().map(|deps| deps.iter().map(String::as_str).collect())
    }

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

/// `English()`, optionally with the `sentencizer` pipe, or a trained
/// English pipeline.
#[derive(Debug)]
pub struct SpacyPipeline {
    tokenizer: Tokenizer,
    sentencizer: Option<Vec<String>>,
    #[cfg(feature = "spacy-models")]
    model: Option<model::Model>,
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
            #[cfg(feature = "spacy-models")]
            model: None,
            max_length: SPACY_DEFAULT_MAX_LENGTH,
        })
    }

    /// `spacy.load(name)` as `_make_spacy_pipeline_for_splitting` calls it:
    /// `blank:en` is a blank English pipeline (no sentence boundaries); any
    /// other name is an installed model package or a path to a model
    /// directory (this needs the `spacy-models` feature).
    ///
    /// # Errors
    /// spaCy's `E050` (or `E941` for the old shortcuts) when there is no such
    /// model, and an error for models that cannot be read or use components
    /// or layers that are not ported.
    pub fn load(name: &str) -> Result<Self> {
        Self::load_excluding(name, &[])
    }

    /// `spacy.load(name, exclude=exclude)`: the named components are not
    /// loaded.
    ///
    /// # Errors
    /// As [`SpacyPipeline::load`].
    pub fn load_excluding(name: &str, exclude: &[&str]) -> Result<Self> {
        if name == "blank:en" {
            return Ok(Self {
                tokenizer: Tokenizer::english()?,
                sentencizer: None,
                #[cfg(feature = "spacy-models")]
                model: None,
                max_length: SPACY_DEFAULT_MAX_LENGTH,
            });
        }
        #[cfg(feature = "spacy-models")]
        if let Some(dir) = model::find(name)? {
            let (tokenizer, model) = model::load(&dir, exclude)?;
            return Ok(Self {
                tokenizer,
                sentencizer: None,
                model: Some(model),
                max_length: SPACY_DEFAULT_MAX_LENGTH,
            });
        }
        #[cfg(not(feature = "spacy-models"))]
        let _ = exclude;
        Err(model_not_found(name))
    }

    /// `nlp.max_length`.
    pub fn max_length(&self) -> usize {
        self.max_length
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
    /// `E088` for texts longer than `max_length` characters, and an error
    /// when a model's weights do not fit together.
    pub fn call(&self, text: &str) -> Result<SpacyDoc> {
        let length = text.chars().count();
        if length > self.max_length {
            return Err(e088(length, self.max_length));
        }
        let tokens = self.tokenizer.tokenize(text)?;
        #[cfg(feature = "spacy-models")]
        if let Some(model) = &self.model {
            let found = model.run(&tokens)?;
            return Ok(SpacyDoc {
                tokens,
                sent_starts: found.sent_starts,
                tags: found.tags,
                heads: found.heads,
                deps: found.deps,
            });
        }
        let sent_starts = self.sentencizer.as_ref().map(|punct| predict(&tokens, punct));
        Ok(SpacyDoc { tokens, sent_starts, ..SpacyDoc::default() })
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
    /// only applies to loaded models); any other pipeline is loaded without
    /// its `ner` and `tagger` by [`SpacyPipeline::load_excluding`].
    ///
    /// # Errors
    /// When the pipeline cannot be loaded (spaCy's `E050`/`E941` when the
    /// model is not installed).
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
            SpacyPipeline::load_excluding(pipeline, &["ner", "tagger"])?.with_max_length(max_length)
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
