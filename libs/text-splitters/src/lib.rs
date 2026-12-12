//! Text splitters, ported from Python's `langchain-text-splitters`.
//!
//! Splitters return owned chunks: merged chunks may join parts with a
//! separator, and token splitters decode text, so chunks are not always
//! slices of the input.

mod base;
mod character;
mod code;
#[cfg(feature = "html")]
mod html;
mod json;
#[cfg(feature = "konlpy")]
mod konlpy;
mod language;
mod markdown;
#[cfg(feature = "nltk")]
mod nltk;
mod py_str;
mod pyregex;
mod recursive;
mod semantic;
mod sentence_transformers;
mod spacy;
#[cfg(feature = "tiktoken")]
mod token;

pub use base::{
    HuggingFaceTokenizer, KeepSeparator, SplitterConfig, TextSplitter, Tokenizer,
    split_text_on_tokens,
};
pub use character::CharacterTextSplitter;
pub use code::{
    JSFrameworkTextSplitter, LatexTextSplitter, MarkdownTextSplitter, PythonCodeTextSplitter,
};
#[cfg(feature = "html")]
pub use html::{
    CustomHandler, HtmlElement, HtmlHeaderTextSplitter, HtmlSection, HtmlSectionSplitter,
    HtmlSemanticPreservingSplitter,
};
pub use json::RecursiveJsonSplitter;
#[cfg(feature = "konlpy")]
pub use konlpy::KonlpyTextSplitter;
pub use language::Language;
pub use markdown::{ExperimentalMarkdownSyntaxTextSplitter, LineType, MarkdownHeaderTextSplitter};
#[cfg(feature = "nltk")]
pub use nltk::{
    NLTKTextSplitter, PunktParameters, PunktSentenceTokenizer, PunktTokenizer, nltk_data_path,
    sent_tokenize, word_tokenize,
};
pub use recursive::RecursiveCharacterTextSplitter;
pub use semantic::{BreakpointThresholdType, DEFAULT_SENTENCE_SPLIT_REGEX, SemanticChunker};
pub use sentence_transformers::{
    SentenceTransformersTokenTextSplitter, SentenceTransformersTokenizer,
};
#[cfg(feature = "spacy-install")]
pub use spacy::SpacyModelWheel;
#[cfg(feature = "spacy-models")]
pub use spacy::spacy_models_dir;
pub use spacy::{
    SENTENCIZER_DEFAULT_PUNCT_CHARS, SPACY_DEFAULT_MAX_LENGTH, SpacyDoc, SpacyPipeline,
    SpacyTextSplitter, is_spacy_os_error,
};
#[cfg(feature = "tiktoken")]
pub use token::{SpecialTokens, TiktokenEncoder, TiktokenOptions, TokenTextSplitter};
