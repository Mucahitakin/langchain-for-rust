//! Token splitting with the bundled tiktoken encodings, ported from Python's
//! integration tests (no download is needed).

#![allow(clippy::unwrap_used)]
#![cfg(feature = "tiktoken")]

use langchain_text_splitters::*;

fn config(size: usize, overlap: usize) -> SplitterConfig {
    SplitterConfig::new(size, overlap).unwrap()
}

#[test]
fn token_text_splitter() {
    let options = TiktokenOptions::default();
    let splitter = TokenTextSplitter::new(config(5, 0), &options).unwrap();
    assert_eq!(splitter.encoding_name(), "gpt2");
    assert_eq!(
        splitter.split_text(&"abcdef".repeat(5)).unwrap(),
        ["abcdefabcdefabc", "defabcdefabcdef"]
    );
    let splitter = TokenTextSplitter::new(config(5, 1), &options).unwrap();
    assert_eq!(
        splitter.split_text(&"abcdef".repeat(5)).unwrap(),
        ["abcdefabcdefabc", "abcdefabcdefabc", "abcdef"]
    );
}

#[test]
fn token_text_splitter_from_model_name() {
    let options = TiktokenOptions::default().with_model_name("gpt-4.1-mini");
    let splitter = TokenTextSplitter::from_tiktoken_encoder(config(5, 0), &options).unwrap();
    assert_eq!(splitter.encoding_name(), "o200k_base");
    let unknown = TiktokenOptions::default().with_model_name("not-a-model");
    assert!(TokenTextSplitter::new(config(5, 0), &unknown).is_err());
    let unknown = TiktokenOptions::default().with_encoding_name("nope");
    assert!(TokenTextSplitter::new(config(5, 0), &unknown).is_err());
}

#[test]
fn character_text_splitter_from_tiktoken() {
    let options = TiktokenOptions::default();
    let splitter =
        CharacterTextSplitter::from_tiktoken_encoder(config(5, 0), &options, "\n\n").unwrap();
    assert_eq!(splitter.config().length(&"abcdef".repeat(5)).unwrap(), 10);
    let splitter =
        RecursiveCharacterTextSplitter::from_tiktoken_encoder(config(3, 0), &options).unwrap();
    assert_eq!(splitter.split_text("foo bar baz").unwrap(), ["foo bar", "baz"]);
}

#[test]
fn special_tokens_follow_python_rules() {
    let text = "a<|endoftext|>b";
    let strict = TiktokenEncoder::new(&TiktokenOptions::default()).unwrap();
    let error = strict.encode(text).unwrap_err().to_string();
    assert!(error.contains("disallowed special token '<|endoftext|>'"), "{error}");

    let allowed = TiktokenOptions::default().with_allowed_special(SpecialTokens::All);
    let encoder = TiktokenEncoder::new(&allowed).unwrap();
    assert!(encoder.encode(text).unwrap().contains(&50256));

    let plain = TiktokenOptions::default().with_disallowed_special(SpecialTokens::none());
    let encoder = TiktokenEncoder::new(&plain).unwrap();
    assert!(!encoder.encode(text).unwrap().contains(&50256));

    let splitter = TokenTextSplitter::new(config(5, 0), &TiktokenOptions::default()).unwrap();
    assert!(splitter.split_text(text).is_err());
}

#[test]
fn decodes_partial_characters_with_replacement() {
    let encoder = TiktokenEncoder::new(&TiktokenOptions::default()).unwrap();
    let tokens = encoder.encode("🦀").unwrap();
    assert!(tokens.len() > 1);
    let first = encoder.decode(&tokens[..1]).unwrap();
    assert!(first.contains('\u{fffd}'));
    assert_eq!(encoder.decode(&tokens).unwrap(), "🦀");
}
