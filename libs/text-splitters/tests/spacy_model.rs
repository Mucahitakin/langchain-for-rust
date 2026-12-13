//! Trained spaCy pipelines, with a tiny synthetic model: random weights in
//! the layout of `en_core_web_md` (static vectors included), and the output
//! that a numpy implementation of the spaCy and thinc sources gives for it.
#![cfg(feature = "spacy-models")]
#![allow(clippy::unwrap_used)]

use langchain_text_splitters::{SpacyPipeline, SpacyTextSplitter, SplitterConfig, TextSplitter};
use serde_json::Value;

const MODEL: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/spacy/en_test_model/en_test_model-1.0.0");

fn expected() -> Vec<Value> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/spacy/expected.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn tags_parses_and_sentences_match_the_reference() {
    let nlp = SpacyPipeline::load(MODEL).unwrap();
    for case in expected() {
        let text = case["text"].as_str().unwrap();
        let doc = nlp.call(text).unwrap();
        assert_eq!(serde_json::json!(doc.tokens()), case["tokens"], "{text}");
        assert_eq!(serde_json::json!(doc.tags().unwrap()), case["tags"], "{text}");
        assert_eq!(serde_json::json!(doc.deps().unwrap()), case["deps"], "{text}");
        assert_eq!(serde_json::json!(doc.heads().unwrap()), case["heads"], "{text}");
        // The number of characters before each sentence gives its start.
        let mut starts = Vec::new();
        let (mut token, mut at, mut sent_at) = (0, 0, 0);
        for (_, with_ws) in doc.sents().unwrap() {
            while at < sent_at {
                let word = doc.tokens()[token];
                at += word.len();
                at += usize::from(text[at..].starts_with(' '));
                token += 1;
            }
            starts.push(token);
            sent_at += with_ws.len();
        }
        assert_eq!(serde_json::json!(starts), case["sent_starts"], "{text}");
        assert_eq!(doc.text(), text);
    }
}

#[test]
fn excluded_components_are_not_loaded() {
    let nlp = SpacyPipeline::load_excluding(MODEL, &["tagger", "parser"]).unwrap();
    let doc = nlp.call("The cat ran. It sees him.").unwrap();
    assert!(doc.tags().is_none() && doc.heads().is_none());
    assert!(doc.sents().unwrap_err().to_string().contains("[E030]"));
    assert!(nlp.call("").unwrap().sents().unwrap().is_empty());
}

#[test]
fn splitter_merges_the_model_sentences() {
    let case =
        expected().into_iter().find(|c| c["sent_starts"].as_array().unwrap().len() > 2).unwrap();
    let text = case["text"].as_str().unwrap();
    let config = SplitterConfig::new(1, 0).unwrap();
    let splitter = SpacyTextSplitter::new(config, " ", MODEL, 1_000_000, true).unwrap();
    let chunks = splitter.split_text(text).unwrap();
    assert!(chunks.len() > 1, "{chunks:?}");
    let squash = |s: &str| s.split_whitespace().collect::<String>();
    assert_eq!(squash(&chunks.concat()), squash(text));
}

#[test]
fn load_errors() {
    let error = |name: &str| SpacyPipeline::load(name).unwrap_err().to_string();
    assert!(error("no_such_model").contains("[E050] Can't find model 'no_such_model'."));
    assert!(error("en").contains("[E941]") || std::path::Path::new("en").exists());
    let package = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/spacy/en_test_model");
    assert!(error(package).contains("[E053] Could not read config file"));
}

/// Set `LANGCHAIN_TEST_SPACY_MODEL` to the folder of an unpacked
/// `en_core_web_sm` 3.8.0 (the one with `config.cfg`) to run this.
#[test]
fn the_real_english_model_parses() {
    let Ok(path) = std::env::var("LANGCHAIN_TEST_SPACY_MODEL") else { return };
    let nlp = SpacyPipeline::load_excluding(&path, &["ner", "lemmatizer"]).unwrap();
    let doc = nlp.call("Autonomous cars shift insurance liability toward manufacturers").unwrap();
    assert_eq!(doc.tags().unwrap(), ["JJ", "NNS", "VBP", "NN", "NN", "IN", "NNS"]);
    assert_eq!(doc.deps().unwrap(), ["amod", "nsubj", "ROOT", "compound", "dobj", "prep", "pobj"]);
    assert_eq!(doc.heads().unwrap(), [1, 2, 2, 4, 2, 2, 5]);
    let doc = nlp.call("Dr. Smith paid $3.50 at 5 p.m. on Jan. 3rd. He didn't like it!").unwrap();
    let sentences: Vec<_> = doc.sents().unwrap().into_iter().map(|(text, _)| text).collect();
    assert_eq!(sentences, ["Dr. Smith paid $3.50 at 5 p.m. on Jan. 3rd.", "He didn't like it!"]);
}
