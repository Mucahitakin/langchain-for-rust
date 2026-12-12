//! `sent_tokenize`, `word_tokenize` and `pos_tag` of `unstructured`
//! (`unstructured.nlp.tokenize`, 0.27.39): the spaCy model
//! `en_core_web_sm`, run by `langchain-text-splitters`.
//!
//! On first use the installed model is loaded (see
//! [`SpacyPipeline`] for where it is looked up). As in Python, when it is
//! not found the pinned wheel is downloaded from the spaCy releases on
//! GitHub, checked against its SHA-256 and installed, unless the
//! `UNSTRUCTURED_SPACY_AUTO_INSTALL` environment variable is set to
//! something other than `true`, `1` or `t`. It is installed into
//! [`spacy_models_dir`](langchain_text_splitters::spacy_models_dir), as
//! there is no site-packages folder here.
//!
//! When there is no model in the end, classifying text fails with the error
//! Python raises. Nothing is remembered then: the next text tries again.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use langchain_core::{Error, Result};
#[cfg(not(test))]
use langchain_text_splitters::SpacyModelWheel;
use langchain_text_splitters::SpacyPipeline;

use super::unstructured_elements::is_python_upper;

/// `CACHE_MAX_SIZE`
const CACHE_MAX_SIZE: usize = 128;

#[cfg(not(test))]
const SPACY_MODEL: SpacyModelWheel<'static> = SpacyModelWheel {
    name: "en_core_web_sm",
    url: "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
    sha256: "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85",
};

#[cfg(not(test))]
const SPACY_EXCLUDE: &[&str] = &["ner", "lemmatizer", "attribute_ruler"];

const POS_VERB_TAGS: &[&str] = &["VB", "VBG", "VBD", "VBN", "VBP", "VBZ"];

/// What the classifiers read of a text's `Doc`.
#[derive(Debug)]
pub(super) struct Analysis {
    /// `word_tokenize(text)`
    pub(super) words: Vec<String>,
    /// `sent_tokenize(text)`
    pub(super) sentences: Vec<String>,
    /// Whether a tag of `pos_tag(text)` is in `POS_VERB_TAGS`.
    pub(super) has_verb: bool,
}

/// The pipeline, once loaded.
static NLP: Mutex<Option<Arc<SpacyPipeline>>> = Mutex::new(None);

static CACHE: Mutex<VecDeque<(String, Arc<Analysis>)>> = Mutex::new(VecDeque::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sets the pipeline the text classifiers use in this process, instead of
/// loading (or installing) `en_core_web_sm` on first use. It should have a
/// tagger and set sentence boundaries. `None` goes back to loading the
/// model on the next use.
pub fn set_spacy_pipeline(pipeline: Option<Arc<SpacyPipeline>>) {
    let mut nlp = lock(&NLP);
    *nlp = pipeline;
    lock(&CACHE).clear();
}

/// `_get_nlp`. The lock is held while loading, so that only one thread
/// does it. As with `lru_cache`, an error is not remembered.
fn get_nlp() -> Result<Arc<SpacyPipeline>> {
    let mut nlp = lock(&NLP);
    if let Some(pipeline) = &*nlp {
        return Ok(pipeline.clone());
    }
    let pipeline = Arc::new(load_spacy_model()?);
    *nlp = Some(pipeline.clone());
    Ok(pipeline)
}

/// Unit tests never look for the model or download it: they use one whose
/// tagger knows a list of verbs.
#[cfg(test)]
fn load_spacy_model() -> Result<SpacyPipeline> {
    SpacyPipeline::load(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/en_word_list_model"))
}

/// `_load_spacy_model`
#[cfg(not(test))]
fn load_spacy_model() -> Result<SpacyPipeline> {
    if auto_install(std::env::var("UNSTRUCTURED_SPACY_AUTO_INSTALL").ok()) {
        return SpacyPipeline::load_or_install(&SPACY_MODEL, SPACY_EXCLUDE);
    }
    SpacyPipeline::load_excluding(SPACY_MODEL.name, SPACY_EXCLUDE).map_err(|error| {
        if langchain_text_splitters::is_spacy_os_error(&error) { not_installed() } else { error }
    })
}

/// The `RuntimeError` of `_load_spacy_model` when nothing is installed at
/// run time.
fn not_installed() -> Error {
    Error::Config(
        "spaCy model en_core_web_sm is not installed and runtime installation is disabled by \
         UNSTRUCTURED_SPACY_AUTO_INSTALL. Pre-install it with: python -m spacy download \
         en_core_web_sm"
            .into(),
    )
}

/// `env_config.UNSTRUCTURED_SPACY_AUTO_INSTALL`, `True` by default.
fn auto_install(value: Option<String>) -> bool {
    value
        .filter(|v| !v.is_empty())
        .is_none_or(|v| matches!(v.to_lowercase().as_str(), "true" | "1" | "t"))
}

/// The analysis of `text`, cached for the latest texts.
pub(super) fn analyze(text: &str) -> Result<Arc<Analysis>> {
    let nlp = get_nlp()?;
    {
        let mut cache = lock(&CACHE);
        if let Some(at) = cache.iter().position(|(key, _)| key == text)
            && let Some(entry) = cache.remove(at)
        {
            let found = entry.1.clone();
            cache.push_back(entry);
            return Ok(found);
        }
    }
    let analysis = Arc::new(run_pipeline(&nlp, text)?);
    let mut cache = lock(&CACHE);
    if cache.len() >= CACHE_MAX_SIZE {
        cache.pop_front();
    }
    cache.push_back((text.to_owned(), analysis.clone()));
    Ok(analysis)
}

/// `_run_pipeline`
fn run_pipeline(nlp: &SpacyPipeline, text: &str) -> Result<Analysis> {
    let length = text.chars().count();
    let text = if length > nlp.max_length() {
        tracing::warn!(
            "Input text of length {length} exceeds spaCy max_length={}; truncating for partition \
             heuristics.",
            nlp.max_length()
        );
        truncate(text, nlp.max_length())
    } else {
        text
    };
    let doc = nlp.call(text)?;
    Ok(Analysis {
        words: doc.tokens().iter().map(ToString::to_string).collect(),
        sentences: doc.sents()?.into_iter().map(|(text, _)| text).collect(),
        has_verb: doc.tags().is_some_and(|tags| tags.iter().any(|t| POS_VERB_TAGS.contains(t))),
    })
}

/// `text[:max_length]`, cut at the last space of its last 256 characters.
fn truncate(text: &str, max_length: usize) -> &str {
    let byte = |n: usize| text.char_indices().nth(n).map_or(text.len(), |(i, _)| i);
    let (start, end) = (byte(max_length.saturating_sub(256)), byte(max_length));
    &text[..text[start..end].rfind(' ').map_or(end, |space| start + space)]
}

/// `contains_verb`
pub(super) fn contains_verb(text: &str) -> Result<bool> {
    Ok(if is_python_upper(text) {
        analyze(&text.to_lowercase())?.has_verb
    } else {
        analyze(text)?.has_verb
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn truncates_at_a_space_near_the_limit() {
        assert_eq!(truncate("one two three", 9), "one two");
        assert_eq!(truncate("\u{e9}\u{e9}\u{e9}\u{e9}", 3), "\u{e9}\u{e9}\u{e9}");
        let far = format!("a {}", "b".repeat(400));
        assert_eq!(truncate(&far, 300).len(), 300);
    }

    #[test]
    fn auto_install_setting() {
        let set = |v: &str| auto_install(Some(v.to_owned()));
        assert!(auto_install(None) && set("") && set("True") && set("1") && set("T"));
        assert!(not_installed().to_string().contains("python -m spacy download en_core_web_sm"));
        assert!(!set("false") && !set("0") && !set("yes"));
    }

    #[test]
    fn verbs_words_and_sentences() {
        assert!(contains_verb("the cat was seen by him").unwrap());
        assert!(contains_verb("THE CAT WAS SEEN").unwrap());
        assert!(!contains_verb("the cat over him").unwrap());
        let found = analyze("The cat ran. It sees him!").unwrap();
        assert_eq!(found.sentences, ["The cat ran.", "It sees him!"]);
        assert_eq!(found.words, ["The", "cat", "ran", ".", "It", "sees", "him", "!"]);
    }
}
