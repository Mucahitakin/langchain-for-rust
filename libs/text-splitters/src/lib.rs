//! Text splitters.
//!
//! Chunks are slices of the input, so splitting copies no text until you ask
//! for owned [`Document`](langchain_core::Document)s.

mod base;
mod character;
mod language;
mod recursive;

pub use base::{SplitterConfig, TextSplitter};
pub use character::CharacterTextSplitter;
pub use language::Language;
pub use recursive::RecursiveCharacterTextSplitter;
