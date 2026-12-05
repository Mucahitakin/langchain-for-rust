//! Behaviour of the public splitters.

#![allow(clippy::unwrap_used)]

use langchain_core::Document;
use langchain_text_splitters::*;

fn recursive(size: usize, overlap: usize) -> RecursiveCharacterTextSplitter {
    RecursiveCharacterTextSplitter::new(SplitterConfig::new(size, overlap).unwrap())
}

/// Input and output follow the upstream Python test suite.
#[test]
fn matches_upstream_example() {
    let text = "Hi.\n\nI'm Harrison.\n\nHow? Are? You?\nOkay then f f f f.\n\
        This is a weird text to write, but gotta test the splittingggg some how.\n\nBye!\n\n-H.";
    assert_eq!(
        recursive(10, 1).split_text(text),
        [
            "Hi.",
            "I'm",
            "Harrison.",
            "How? Are?",
            "You?",
            "Okay then",
            "f f f f.",
            "This is a",
            "weird",
            "text to",
            "write,",
            "but gotta",
            "test the",
            "splitting",
            "gggg",
            "some how.",
            "Bye!",
            "-H.",
        ]
    );
}

#[test]
fn character_splitter_overlaps() {
    let split = |text, size, overlap| {
        CharacterTextSplitter::new(SplitterConfig::new(size, overlap).unwrap(), " ")
            .unwrap()
            .split_text(text)
    };
    assert_eq!(split("foo bar baz 123", 7, 3), ["foo bar", "bar baz", "baz 123"]);
    assert_eq!(split("foo bar baz a a", 3, 1), ["foo", "bar", "baz", "a a"]);
    assert_eq!(split("foobarbaz x", 3, 0), ["foobarbaz", "x"]);
}

#[test]
fn never_exceeds_the_size_or_loses_text() {
    let text = "Çok güzel 🦀 bir gün. ".repeat(40) + &"uzunkelime".repeat(30) + "\n\nson";
    let visible = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    for size in [1, 2, 7, 50, 10_000] {
        let chunks = recursive(size, 0).split_text(&text);
        assert!(chunks.iter().all(|c| c.chars().count() <= size));
        assert_eq!(visible(&chunks.concat()), visible(&text), "size {size}");
    }
}

#[test]
fn records_character_offsets_and_metadata() {
    let source = Document::new("şey bir\n\nşey iki").with_metadata("source", "x");
    let parts = recursive(8, 0).split_documents(&[source]);
    let found: Vec<_> = parts
        .iter()
        .map(|d| (d.page_content.as_str(), d.metadata["start_index"].as_u64()))
        .collect();
    assert_eq!(found, [("şey bir", Some(0)), ("şey iki", Some(9))]);
    assert_eq!(parts[1].metadata["source"], "x");
}

#[test]
fn handles_empty_text_and_bad_configuration() {
    assert!(recursive(5, 0).split_text("  \n ").is_empty());
    assert!(SplitterConfig::new(0, 0).is_err());
    assert!(SplitterConfig::new(5, 5).is_err());
}

#[test]
fn uses_the_custom_length_function() {
    let config =
        SplitterConfig::new(2, 0).unwrap().with_length_function(|s| s.split_whitespace().count());
    let splitter = CharacterTextSplitter::new(config, " ").unwrap();
    assert_eq!(splitter.split_text("bir iki üç dört"), ["bir iki", "üç dört"]);
}

#[test]
fn splits_markdown_on_headings() {
    let config = SplitterConfig::new(20, 0).unwrap();
    let splitter = RecursiveCharacterTextSplitter::for_language(config, Language::Markdown);
    assert_eq!(
        splitter.split_text("# A\ntext one\n## B\ntext two"),
        ["# A\ntext one", "## B\ntext two"]
    );
}
