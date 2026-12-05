//! Subtitle loading, with the `srt` feature.

#![cfg(feature = "srt")]
#![allow(clippy::unwrap_used)]

use langchain_document_loaders::{DirectoryLoader, DocumentLoader, Error, SrtLoader};
use serde_json::json;

fn text(input: &str) -> String {
    let docs = SrtLoader::from_bytes(input).load().unwrap();
    assert_eq!(docs.len(), 1);
    docs[0].page_content.clone()
}

#[test]
fn subrip_cues_are_joined_by_spaces() {
    let srt = "1\n00:00:01,000 --> 00:00:02,000\nHello <i>there</i>,\n<b>friend</b>.\n\n\
               2\n00:00:03,000 --> 00:00:04,500\n{\\an8}Second   cue\n\n\
               3\n00:00:05,000 --> 00:00:06,000\n<font color=\"#ff0000\">Red</font> &amp; done\n";
    let docs = SrtLoader::from_bytes(srt).with_source_name("movie.srt").load().unwrap();
    assert_eq!(docs[0].page_content, "Hello there, friend. Second cue Red & done");
    assert_eq!(docs[0].metadata["source"], json!("movie.srt"));
}

#[test]
fn bom_crlf_and_missing_trailing_blank_line() {
    let srt = "\u{feff}1\r\n00:00:01,000 --> 00:00:02,000\r\nFirst\r\n\r\n\r\n\
               2\r\n00:00:03,000 --> 00:00:04,000\r\nLast line";
    assert_eq!(text(srt), "First Last line");
    // Old Mac line endings.
    assert_eq!(
        text("1\r00:00:01,000 --> 00:00:02,000\rA\r\r2\r00:00:03,000 --> 00:00:04,000\rB"),
        "A B"
    );
}

#[test]
fn prose_angle_brackets_are_kept() {
    let srt = "1\n00:00:01,000 --> 00:00:02,000\n1 < 2 and 3 > 2\n";
    assert_eq!(text(srt), "1 < 2 and 3 > 2");
}

#[test]
fn webvtt() {
    let vtt = "WEBVTT - Some title\n\nNOTE this is a comment\nspanning lines\n\nSTYLE\n::cue { color: red }\n\n\
               intro\n00:00.000 --> 00:01.000 align:start position:10%\n<v Bob>Hi <c.yellow>there</c>\n\n\
               00:00:02.000 --> 00:00:03.000\nTom &amp; Jerry<00:00:02.500> again\n";
    assert_eq!(text(vtt), "Hi there Tom & Jerry again");
}

#[test]
fn blank_and_malformed_input() {
    assert_eq!(text(""), "");
    assert_eq!(text("\n\n  \n"), "");
    assert_eq!(text("WEBVTT\n"), "");
    let error = SrtLoader::from_bytes("just some text\nwithout cues\n").load().unwrap_err();
    assert!(matches!(error, Error::Parse { format: "srt", .. }), "{error}");
}

#[test]
fn invalid_utf8() {
    let data = b"1\n00:00:01,000 --> 00:00:02,000\nCaf\xe9\n".to_vec();
    let error = SrtLoader::from_bytes(data.clone()).load().unwrap_err();
    assert!(matches!(error, Error::InvalidUtf8 { .. }), "{error}");
    let docs = SrtLoader::from_bytes(data).lossy().load().unwrap();
    assert_eq!(docs[0].page_content, "Caf\u{fffd}");
}

#[test]
fn long_lines_of_brackets_stay_fast() {
    let line = "<".repeat(200_000) + &"{\\".repeat(100_000);
    let srt = format!("1\n00:00:01,000 --> 00:00:02,000\n{line}\n");
    assert_eq!(text(&srt).len(), line.len());
}

#[test]
fn directory_loader_reads_subtitles() {
    let root = std::env::temp_dir().join(format!("lc-doc-loaders-srt-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("a.srt"), "1\n00:00:01,000 --> 00:00:02,000\nfrom srt\n").unwrap();
    std::fs::write(root.join("b.vtt"), "WEBVTT\n\n00:01.000 --> 00:02.000\nfrom vtt\n").unwrap();
    let docs = DirectoryLoader::new(&root).load();
    let _ = std::fs::remove_dir_all(&root);
    let texts: Vec<String> = docs.unwrap().into_iter().map(|d| d.page_content).collect();
    assert_eq!(texts, ["from srt", "from vtt"]);
}
