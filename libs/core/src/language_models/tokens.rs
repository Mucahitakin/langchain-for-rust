//! The base model's token count, Python's
//! `BaseLanguageModel.get_num_tokens_from_messages`.

use crate::messages::Message;
use crate::{Error, Result};

/// `BaseLanguageModel.get_num_tokens_from_messages` without a custom
/// tokenizer: for each message, the GPT-2 tokens (`GPT2TokenizerFast`,
/// tiktoken's `gpt2` encoding, special tokens recognized as the Hugging
/// Face tokenizer does) of `get_buffer_string([message])`, summed. Tools
/// are not counted, as in Python.
///
/// # Errors
///
/// [`Error::Config`] when the GPT-2 encoding cannot be loaded.
pub fn gpt2_num_tokens_from_messages(messages: &[Message]) -> Result<usize> {
    let bpe = tiktoken_rs::bpe_for_tokenizer(tiktoken_rs::tokenizer::Tokenizer::Gpt2)
        .map_err(|e| Error::Config(format!("cannot load the GPT-2 encoding: {e}")))?;
    Ok(messages
        .iter()
        .map(|m| {
            let text = crate::prompts::get_buffer_string(std::slice::from_ref(m), "Human", "AI");
            bpe.encode_with_special_tokens(&text).len()
        })
        .sum())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_gpt2_tokens_of_each_buffer_string() {
        let messages = [Message::human("Hello"), Message::ai("Hi there")];
        // "Human: Hello" is 3 tokens, "AI: Hi there" 4.
        assert_eq!(gpt2_num_tokens_from_messages(&messages).ok(), Some(7));
        // "Human: " then the special token as one, as the Hugging Face
        // tokenizer has it.
        let special = [Message::human("<|endoftext|>")];
        assert_eq!(gpt2_num_tokens_from_messages(&special).ok(), Some(4));
    }
}
