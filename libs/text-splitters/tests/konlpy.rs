//! `KonlpyTextSplitter` on the KoNLPy and the JVM installed on this machine.
//! Runs only when `LANGCHAIN_TEST_KONLPY` is set.

#![cfg(feature = "konlpy")]
#![allow(clippy::unwrap_used)]

use langchain_text_splitters::{KonlpyTextSplitter, SplitterConfig, TextSplitter};

#[test]
fn splits_korean_sentences() {
    if std::env::var_os("LANGCHAIN_TEST_KONLPY").is_none() {
        eprintln!("skipped: set LANGCHAIN_TEST_KONLPY to run the KoNLPy test");
        return;
    }
    // The example in the documentation of `konlpy.tag.Kkma.sentences`.
    let text = "그래도 계속 공부합니다. 재밌으니까!";
    let config = SplitterConfig::new(20, 0).unwrap();
    let splitter = KonlpyTextSplitter::new(config, "\n\n").unwrap();
    assert_eq!(splitter.split_text(text).unwrap(), ["그래도 계속 공부합니다.", "재밌으니까!"]);
    assert_eq!(splitter.split_text("  \n").unwrap(), Vec::<String>::new());
    // Other threads and splitters share the JVM.
    let again = std::thread::spawn(move || {
        let config = SplitterConfig::new(100, 0).unwrap();
        let other = KonlpyTextSplitter::new(config, " ").unwrap();
        (splitter.split_text(text).unwrap(), other.split_text(text).unwrap())
    });
    let (first, other) = again.join().unwrap();
    assert_eq!(first.len(), 2);
    assert_eq!(other, [text]);
}
