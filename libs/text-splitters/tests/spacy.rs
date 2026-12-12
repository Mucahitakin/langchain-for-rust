//! `SpacyTextSplitter` with the ported `sentencizer` pipeline.
#![allow(clippy::unwrap_used)]

use langchain_text_splitters::{SpacyPipeline, SpacyTextSplitter, SplitterConfig, TextSplitter};

fn tokens(text: &str) -> Vec<String> {
    let nlp = SpacyPipeline::english_sentencizer().unwrap();
    nlp.call(text).unwrap().tokens().into_iter().map(str::to_owned).collect()
}

fn sents(text: &str) -> Vec<String> {
    let nlp = SpacyPipeline::english_sentencizer().unwrap();
    let doc = nlp.call(text).unwrap();
    assert_eq!(doc.text(), text);
    doc.sents().unwrap().into_iter().map(|(t, _)| t).collect()
}

#[test]
fn tokenizer_matches_spacy_documentation_examples() {
    assert_eq!(
        tokens("\u{201c}Let\u{2019}s go to N.Y.!\u{201d}"),
        ["\u{201c}", "Let", "\u{2019}s", "go", "to", "N.Y.", "!", "\u{201d}"]
    );
    assert_eq!(
        tokens("Apple is looking at buying U.K. startup for $1 billion"),
        ["Apple", "is", "looking", "at", "buying", "U.K.", "startup", "for", "$", "1", "billion"]
    );
}

#[test]
fn tokenizer_special_cases_affixes_and_urls() {
    assert_eq!(
        tokens("He said \"Hi.\" Don't! I'm sure y'all can't."),
        [
            "He", "said", "\"", "Hi", ".", "\"", "Do", "n't", "!", "I", "'m", "sure", "y'", "all",
            "ca", "n't", "."
        ]
    );
    assert_eq!(tokens("(e.g. 10a.m.)"), ["(", "e.g.", "10", "a.m.", ")"]);
    assert_eq!(
        tokens("Visit https://example.com/a.b?x=1. Mail john.doe@example.com."),
        ["Visit", "https://example.com/a.b?x=1", ".", "Mail", "john.doe@example.com", "."]
    );
    assert_eq!(
        tokens(":-) <3 ¯\\(ツ)/¯ 5km. 5°C."),
        [":-)", "<3", "¯\\(ツ)/¯", "5", "km", ".", "5", "°", "C", "."]
    );
    assert_eq!(
        tokens("well-known 3+4 lower.Upper"),
        ["well", "-", "known", "3", "+", "4", "lower", ".", "Upper"]
    );
    // Whitespace other than a single space becomes tokens.
    assert_eq!(tokens("  a  b\n\nc"), ["  ", "a", " ", "b", "\n\n", "c"]);
}

#[test]
fn sentencizer_abbreviations_quotes_and_emoticons() {
    assert_eq!(
        sents("The U.S. economy grew, e.g. by 3%. Mr. Smith agreed. It's 5p.m. now :-) OK?"),
        ["The U.S. economy grew, e.g. by 3%.", "Mr. Smith agreed.", "It's 5p.m. now :-) OK?"]
    );
    assert_eq!(
        sents("He said \"Hi.\" Then he left... (Really.) Wow!!! Done"),
        ["He said \"Hi.\"", "Then he left... (Really.)", "Wow!!!", "Done"]
    );
    // Whitespace tokens after a period start the next sentence.
    assert_eq!(sents("One.  Two.\n\nThree."), ["One.", " Two.", "\n\nThree."]);
    assert!(sents("").is_empty());
}

#[test]
fn splitter_merges_sentences_with_separator() {
    let config = SplitterConfig::new(4000, 200).unwrap();
    let splitter = SpacyTextSplitter::new(config, "|||", "sentencizer", 1_000_000, true).unwrap();
    assert_eq!(
        splitter.split_text("This is sentence one. And this is sentence two.").unwrap(),
        ["This is sentence one.|||And this is sentence two."]
    );
}

#[test]
fn splitter_keeps_whitespace_when_not_stripping() {
    let config = SplitterConfig::new(4000, 200).unwrap();
    let splitter = SpacyTextSplitter::new(config, "|||", "sentencizer", 1_000_000, false).unwrap();
    assert_eq!(
        splitter.split_text("This is sentence one. And this is sentence two.").unwrap(),
        ["This is sentence one. |||And this is sentence two."]
    );
}

#[test]
fn splitter_default_separator_and_chunking() {
    let config = SplitterConfig::new(30, 0).unwrap();
    let splitter = SpacyTextSplitter::sentencizer(config).unwrap();
    assert_eq!(
        splitter.split_text("Short one. Another short one. A third sentence here.").unwrap(),
        ["Short one.\n\nAnother short one.", "A third sentence here."]
    );
}

#[test]
fn max_length_raises_e088() {
    let config = SplitterConfig::new(4000, 200).unwrap();
    // As in Python, `max_length` is not applied to the sentencizer pipeline.
    let splitter = SpacyTextSplitter::new(config, "\n\n", "sentencizer", 5, true).unwrap();
    assert_eq!(splitter.split_text("More than five.").unwrap(), ["More than five."]);
    let nlp = SpacyPipeline::english_sentencizer().unwrap().with_max_length(5);
    let err = nlp.call("More than five.").unwrap_err().to_string();
    assert!(err.contains("[E088] Text of length 15 exceeds maximum of 5."), "{err}");
    let long = "a".repeat(1_000_001);
    let err = SpacyPipeline::english_sentencizer().unwrap().call(&long).unwrap_err().to_string();
    assert!(err.contains("Text of length 1000001 exceeds maximum of 1000000"), "{err}");
}

#[test]
fn other_pipelines_need_an_installed_model() {
    let config = SplitterConfig::new(4000, 200).unwrap();
    let err =
        SpacyTextSplitter::new(config.clone(), "\n\n", "en_no_such_model_sm", 1_000_000, true)
            .unwrap_err()
            .to_string();
    assert!(err.contains("[E050] Can't find model 'en_no_such_model_sm'."), "{err}");
    let err = SpacyTextSplitter::new(config.clone(), "\n\n", "en", 1_000_000, true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("[E941] Can't find model 'en'."), "{err}");
    // A blank pipeline has no sentence boundaries.
    let blank = SpacyTextSplitter::new(config, "\n\n", "blank:en", 1_000_000, true).unwrap();
    assert!(blank.split_text("Two words").unwrap_err().to_string().contains("[E030]"));
    assert_eq!(blank.split_text("One").unwrap(), ["One"]);
}
