//! Rough sizes.

use langchain_core::Message;
use langchain_core::messages::{count_text_tokens_approximately, count_tokens_approximately};

/// Estimates tokens at four bytes each. Real counts depend on the model and the
/// language, so leave a margin.
pub fn estimate_text_tokens(text: &str) -> usize {
    count_text_tokens_approximately(text)
}

/// Estimates the tokens of a conversation. An image counts as 1,500.
pub fn estimate_tokens(messages: &[Message]) -> usize {
    count_tokens_approximately(messages)
}
