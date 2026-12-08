//! Output parsers: everything in [`langchain_core::output_parsers`], plus the
//! parsers that ask a model to repair a bad reply, `OutputFixingParser`,
//! `RetryOutputParser`, and `RetryWithErrorOutputParser` (Python's
//! `langchain.output_parsers.fix` and `retry`).

mod fix;
mod prompts;
mod retry;

pub use fix::OutputFixingParser;
pub use langchain_core::output_parsers::*;
pub use prompts::{NAIVE_COMPLETION_RETRY, NAIVE_COMPLETION_RETRY_WITH_ERROR, NAIVE_FIX};
pub use retry::{RetryOutputParser, RetryWithErrorOutputParser};

use std::sync::Arc;

use langchain_core::language_models::{BaseLlm, ChatModel, ChatRequest};
use langchain_core::messages::Message;
use langchain_core::prompts::{PromptArgs, PromptTemplate};
use langchain_core::runnables::{BoxRunnable, Runnable};
use langchain_core::utils::python::repr_str;
use langchain_core::{Error, Result};

/// Python's `prompt | llm | StrOutputParser()` with a chat model: the filled
/// prompt is sent as one human message.
struct ChatRetryChain {
    prompt: PromptTemplate,
    model: Arc<dyn ChatModel>,
}

impl Runnable for ChatRetryChain {
    type Input = PromptArgs;
    type Output = String;

    async fn invoke(&self, input: PromptArgs) -> Result<String> {
        let text = self.prompt.format(&input)?;
        let request = ChatRequest::new(vec![Message::human(text)]);
        Ok(self.model.generate(&request).await?.text())
    }
}

/// Python's `prompt | llm | StrOutputParser()` with a text LLM.
struct LlmRetryChain {
    prompt: PromptTemplate,
    llm: Arc<dyn BaseLlm>,
}

impl Runnable for LlmRetryChain {
    type Input = PromptArgs;
    type Output = String;

    async fn invoke(&self, input: PromptArgs) -> Result<String> {
        let text = self.prompt.format(&input)?;
        self.llm.invoke(&text, None).await
    }
}

/// A retry chain from a chat model.
fn chat_chain(
    model: Arc<dyn ChatModel>,
    prompt: PromptTemplate,
) -> BoxRunnable<PromptArgs, String> {
    BoxRunnable::new(ChatRetryChain { prompt, model })
}

/// A retry chain from a text LLM.
fn llm_chain(llm: Arc<dyn BaseLlm>, prompt: PromptTemplate) -> BoxRunnable<PromptArgs, String> {
    BoxRunnable::new(LlmRetryChain { prompt, llm })
}

/// The link LangChain appends to an `OutputParserException` built from a
/// message (`create_message` with `OUTPUT_PARSING_FAILURE`).
const TROUBLESHOOTING: &str = "\nFor troubleshooting, visit: \
    https://docs.langchain.com/oss/python/langchain/errors/OUTPUT_PARSING_FAILURE ";

/// Python's `repr(e)` of an `OutputParserException`, as the fix and retry
/// prompts show it, troubleshooting link included.
fn exception_repr(error: &Error) -> String {
    let message = match error {
        Error::Parse(message) => message.clone(),
        other => other.to_string(),
    };
    format!("OutputParserException({})", repr_str(&format!("{message}{TROUBLESHOOTING}")))
}
