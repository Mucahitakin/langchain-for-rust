//! The Unstructured text classifiers on a spaCy pipeline: the synthetic
//! model of `langchain-text-splitters`, whose weights are random.
#![cfg(any(feature = "unstructured-excel", feature = "unstructured-email"))]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::document_loaders::unstructured_elements::{
    is_possible_narrative_text, is_possible_title,
};
use langchain_community::document_loaders::unstructured_nlp::set_spacy_pipeline;
use langchain_text_splitters::SpacyPipeline;

const FIXTURES: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../text-splitters/tests/fixtures/spacy");

#[test]
fn verbs_and_sentences_come_from_the_model() {
    let model = format!("{FIXTURES}/en_test_model/en_test_model-1.0.0");
    let nlp = Arc::new(SpacyPipeline::load(&model).unwrap());
    set_spacy_pipeline(Some(nlp.clone()));
    let cases: Vec<serde_json::Value> = serde_json::from_str(
        &std::fs::read_to_string(format!("{FIXTURES}/expected.json")).unwrap(),
    )
    .unwrap();
    let (mut narrative, mut title) = (0, 0);
    for case in &cases {
        let text = case["text"].as_str().unwrap();
        let sentences = nlp.call(text).unwrap().sents().unwrap();
        let long = |min: usize| {
            sentences
                .iter()
                .filter(|(s, _)| {
                    // `P*` characters of the fixture's vocabulary.
                    let s: String = s.chars().filter(|c| !"()'.!?\u{2014}".contains(*c)).collect();
                    s.split_whitespace().count() >= min
                })
                .count()
        };
        let has_verb = case["tags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| matches!(t.as_str().unwrap(), "VB" | "VBZ"));
        if long(3) > 1 {
            assert!(is_possible_narrative_text(text).unwrap(), "{text}");
            narrative += 1;
        } else if !has_verb {
            assert!(!is_possible_narrative_text(text).unwrap(), "{text}");
        }
        if text.split(' ').count() <= 12 {
            assert_eq!(is_possible_title(text).unwrap(), long(5) <= 1, "{text}");
            title += 1;
        }
    }
    assert!(narrative > 0 && title > 0, "{narrative} {title}");

    // A model whose tagger knows a list of verbs.
    let words = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/en_word_list_model");
    set_spacy_pipeline(Some(Arc::new(SpacyPipeline::load(words).unwrap())));
    assert!(is_possible_narrative_text("the cat was seen by him").unwrap());
    assert!(!is_possible_narrative_text("the cat over him").unwrap());
}
